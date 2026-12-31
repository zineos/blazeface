"""Internal MegaRT MLIR compiler backend (`Apple 16C ANE` and `CUDA sm_89/sm_120`)."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from blazeface.compile.serialization import export_onnx_bytes
from blazeface.config import DetectorConfig
from blazeface.errors import ConfigurationError, VerificationError
from blazeface.runtime import BackendRunner, Executable
from blazeface.types import CompileTarget, PackedHeadSpec, PrecisionMode

__all__: tuple[str, ...] = (
    "compile_with_megart",
    "is_megart_ane_available",
    "is_megart_available",
)

_SsaValue = tuple[str, str]  # SSA name and Torch dialect type.


def _locate_megart() -> Any:
    spec = importlib.util.find_spec("megart")
    if spec is not None and spec.origin is not None:
        return importlib.import_module("megart")
    sibling_src = Path(__file__).resolve().parents[4] / "megakernel" / "src"
    if (sibling_src / "megart" / "__init__.py").is_file():
        # A runtime-only directory can leave namespace packages in the import cache.
        if "megart" in sys.modules and getattr(sys.modules["megart"], "__file__", None) is None:
            for name, module in tuple(sys.modules.items()):
                if name == "megart" or name.startswith("megart."):
                    if getattr(module, "__file__", None) is None:
                        sys.modules.pop(name, None)
        if str(sibling_src) not in sys.path:
            sys.path.insert(0, str(sibling_src))
        for venv_sp in sorted((sibling_src.parent / ".venv" / "lib").glob("python*/site-packages")):
            if str(venv_sp) not in sys.path:
                sys.path.append(str(venv_sp))
        return importlib.import_module("megart")
    raise ConfigurationError("megart package is not installed or located in sibling workspace")


def is_megart_available() -> bool:
    """Return whether the `megart` compiler package can be imported in this process.

    Returns:
        `True` if `megart` is importable, otherwise `False`.
    """
    try:
        _locate_megart()
        return True
    except Exception:
        return False


def is_megart_ane_available() -> bool:
    """Check whether MegaRT can use the Apple ANE runtime.

    Returns:
        True only when both the compiler import and runtime probe succeed.
    """
    if not is_megart_available():
        return False
    try:
        ane = importlib.import_module("megart.runtime.apple.ane")
        return bool(ane.is_ane_available())
    except Exception:
        return False


def _cnn_asm(program: Any, torch: Any) -> str:
    """Emit generic Torch IR for a single static NCHW graph with external weights."""
    aten = torch.ops.aten
    operations = {
        aten.conv2d.default: "aten.conv2d",
        aten.relu.default: "aten.relu",
        aten.add.Tensor: "aten.add.Tensor",
        aten.upsample_nearest2d.vec: "aten.upsample_nearest2d.vec",
        aten.cat.default: "aten.cat",
    }
    dtypes = {torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16"}
    list_types = {int: "int", float: "float", torch.fx.Node: "vtensor"}
    inputs: list[_SsaValue] = []
    values: dict[Any, _SsaValue] = {}
    body: list[str] = []

    def emit(op: str, args: list[_SsaValue], result: str, attrs: str = "") -> _SsaValue:
        name = f"%{len(body)}"
        refs = ", ".join(ref for ref, _ in args)
        types = ", ".join(kind for _, kind in args)
        body.append(f'    {name} = "torch.{op}"({refs}){attrs} : ({types}) -> {result}')
        return name, result

    def operand(arg: Any) -> _SsaValue:
        if isinstance(arg, torch.fx.Node):
            return values[arg]
        if arg is None:
            return emit("constant.none", [], "!torch.none")
        if type(arg) is int:
            return emit("constant.int", [], "!torch.int", f" <{{value = {arg} : i64}}>")
        if type(arg) is float and math.isfinite(arg):
            return emit("constant.float", [], "!torch.float", f" <{{value = {arg:.17e} : f64}}>")
        if isinstance(arg, (tuple, list)) and arg:
            kind = list_types.get(type(arg[0]))
            if kind and all(type(item) is type(arg[0]) for item in arg):
                items = [operand(item) for item in arg]
                return emit("prim.ListConstruct", items, f"!torch.list<{kind}>")
        raise VerificationError(f"Unsupported FX operand: {arg!r}")

    *nodes, output = program.graph.nodes
    for node in nodes:
        supported_call = node.op == "call_function" and node.target in operations
        if node.op != "placeholder" and not supported_call:
            raise VerificationError(f"Unsupported FX node: {node.op} {node.target}")
        tensor = node.meta.get("val")
        dtype = getattr(tensor, "dtype", None)
        if not isinstance(tensor, torch.Tensor) or dtype not in dtypes:
            raise VerificationError(f"Unsupported FX dtype for {node}: {dtype}")
        # Only external parameters (convolution biases) may be vectors.
        ranks = (1, 4) if node.op == "placeholder" and inputs else (4,)
        if tensor.ndim not in ranks or any(type(d) is not int or d <= 0 for d in tensor.shape):
            raise VerificationError(f"Expected static CNN shape for {node}, got {tensor.shape}")
        shape = ",".join(map(str, tensor.shape))
        result = f"!torch.vtensor<[{shape}],{dtypes[dtype]}>"
        if node.op == "placeholder":
            values[node] = (f"%arg{len(inputs)}", result)
            inputs.append(values[node])
            continue
        # FX omits defaults. Torch IR expects every operand in schema order.
        bound = node.normalized_arguments(program.graph_module, normalize_to_only_use_kwargs=True)
        if bound is None:
            raise VerificationError(f"Cannot bind FX arguments for {node.target}")
        args = [operand(arg) for arg in bound.kwargs.values()]
        values[node] = emit(operations[node.target], args, result)

    if output.op != "output" or len(output.args) != 1 or len(output.args[0]) != 1:
        raise VerificationError("Expected a single FX output")
    returned = output.args[0][0]
    if returned not in values or returned.meta["val"].ndim != 4:
        raise VerificationError("Expected a rank-four FX output")
    ref, result = values[returned]
    types = ", ".join(kind for _, kind in inputs)
    params = ", ".join(f"{name}: {kind}" for name, kind in inputs)
    return "\n".join((
        '"builtin.module"() ({',
        f'  "func.func"() <{{function_type = ({types}) -> {result}, sym_name = "forward"}}> ({{',
        f"  ^bb0({params}):",
        *body,
        f'    "func.return"({ref}) : ({result}) -> ()',
        "  }) : () -> ()",
        "}) : () -> ()",
    ))


def _import_cnn(deploy_model: Any, sample: Any) -> Any:
    """Prefer the live importer and replace only the optional Torch dialect exporter."""
    importer = importlib.import_module("megart.frontend.torch_mlir.importer")
    try:
        return importer.import_cnn_via_torch_mlir(deploy_model, sample)
    except ImportError as error:
        if error.name and error.name.partition(".")[0] != "torch_mlir":
            raise
    except RuntimeError as error:
        if "torch-mlir is unavailable" not in str(error):
            raise

    torch = importlib.import_module("torch")
    exporter = importlib.import_module("megart.frontend.torch_mlir.exporter")
    try:
        prepared = exporter.prepare_skeleton_export(deploy_model, sample)
        param_keys = tuple(key for key, _, _ in prepared.param_specs)
        program = torch.export.export(
            prepared.wrapper, prepared.fake_export_args, strict=False
        ).run_decompositions(decomp_table={})
        signature = exporter.capture_export_signature(
            program, logical_input_names=("x", *param_keys),
            alias_groups=prepared.skeleton.alias_groups,
        )
        exporter.validate_functional_export(
            program, signature, prepared.effective_options, param_keys=param_keys
        )
        generic_asm = _cnn_asm(program, torch)
        weights = exporter.materialize_weight_store(prepared, borrow=False)
        return importer.import_torch_mlir_text(
            generic_asm, weights, param_names=param_keys,
            frontend_options=prepared.effective_options,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise VerificationError(f"Invalid static CNN export: {error}") from error


def _densify_grouped_convs(deploy_model: Any, torch: Any) -> Any:
    """Expand grouped convolutions into equivalent block-diagonal dense convolutions."""
    conv_type = torch.nn.Conv2d
    if not any(isinstance(module, conv_type) and module.groups > 1
               for module in deploy_model.modules()):
        return deploy_model

    dense_model = copy.deepcopy(deploy_model)
    replacements: dict[int, Any] = {}

    def replace_grouped(parent: Any) -> None:
        for name, module in tuple(parent._modules.items()):
            if module is None:
                continue
            if not isinstance(module, conv_type) or module.groups == 1:
                replace_grouped(module)
                continue
            if module.padding_mode != "zeros":
                raise VerificationError(
                    f"Cannot densify grouped Conv2d with padding_mode={module.padding_mode!r}"
                )
            if module.out_channels % module.groups != 0:
                raise VerificationError(
                    "Cannot densify grouped Conv2d when out_channels is not divisible by groups"
                )

            replacement = replacements.get(id(module))
            if replacement is None:
                replacement = conv_type(
                    module.in_channels,
                    module.out_channels,
                    module.kernel_size,
                    stride=module.stride,
                    padding=module.padding,
                    dilation=module.dilation,
                    groups=1,
                    bias=module.bias is not None,
                    padding_mode=module.padding_mode,
                    device=module.weight.device,
                    dtype=module.weight.dtype,
                )
                in_pg = module.in_channels // module.groups
                out_pg = module.out_channels // module.groups
                with torch.no_grad():
                    replacement.weight.zero_()
                    for group in range(module.groups):
                        replacement.weight[
                            group * out_pg : (group + 1) * out_pg,
                            group * in_pg : (group + 1) * in_pg,
                        ].copy_(module.weight[group * out_pg : (group + 1) * out_pg])
                    if module.bias is not None and replacement.bias is not None:
                        replacement.bias.copy_(module.bias)
                replacement.weight.requires_grad_(False)
                if replacement.bias is not None:
                    replacement.bias.requires_grad_(False)
                replacement.training = module.training
                replacements[id(module)] = replacement
            parent._modules[name] = replacement

    replace_grouped(dense_model)
    return dense_model


def compile_with_megart(
    deploy_model: Any,
    config: DetectorConfig,
    *,
    o2o_capable: bool = False,
) -> Executable:
    """Lower a folded single-output detector through `MegaRT` (`16C ANE` or `CUDA sm_89/120`).

    Args:
        deploy_model: Reparameterization-folded eval-mode PyTorch module.
        config: Target `DetectorConfig` specifying `MEGART_ANE` or `MEGART_CUDA_*`.
        o2o_capable: Whether `deploy_model` emits One-to-One NMS-free predictions.

    Returns:
        Immutable `Executable` backed by native `MegaRT` hardware execution.

    Raises:
        ConfigurationError: If `megart` or target accelerator hardware is unavailable.
        VerificationError: If `MegaRT` lowering or single-stage plan validation fails.
    """
    if config.target == CompileTarget.MEGART_ANE and not is_megart_ane_available():
        raise ConfigurationError("MegaRT Apple ANE runtime is disabled or unavailable on this host")
    torch = importlib.import_module("torch")
    megart = _locate_megart()
    spec = PackedHeadSpec.from_input_hw(
        config.input_height, config.input_width, profile=config.profile
    )
    sample = torch.zeros(1, 3, config.input_height, config.input_width, dtype=torch.float32)

    if config.target == CompileTarget.MEGART_ANE:
        ane_pipe = importlib.import_module("megart.compiler.ane_pipeline")
        w_prec = "w8a16" if config.precision == PrecisionMode.W8A16 else "fp16"
        artifact = ane_pipe.compile_pytorch_cnn(deploy_model, sample, weight_precision=w_prec)
        weight_bytes = len(artifact.weight_blob)
        mil_text = getattr(artifact, "mil_program", getattr(artifact, "mil_text", ""))
        mil_bytes = len(mil_text.encode("utf-8")) if isinstance(mil_text, str) else 0
        onnx_bytes = export_onnx_bytes(deploy_model, config, precision=PrecisionMode.FP16)

        def _make_ane_runner() -> tuple[BackendRunner, int, Callable[[], None]]:
            exe = ane_pipe.load_ane_executable(artifact, enable_perf_stats=False)
            in_surfs, out_surfs = exe.allocate_io_surfaces()
            in_spec = exe.input_specs[0]
            out_spec = exe.output_specs[0]
            io_bytes = int(in_spec.required_bytes + out_spec.required_bytes)

            def _run(x_nchw: np.ndarray) -> np.ndarray:
                in_surfs[0].write_tensor(
                    np.ascontiguousarray(x_nchw, dtype=np.float16), spec=in_spec
                )
                exe.evaluate(in_surfs, out_surfs)
                return np.ascontiguousarray(out_surfs[0].read_tensor(spec=out_spec))

            def _close() -> None:
                close_fn = getattr(exe, "close", None)
                if callable(close_fn):
                    close_fn()

            return _run, io_bytes, _close

        return Executable(
            config=config,
            head_spec=spec,
            weight_bytes=weight_bytes,
            onnx_payload=onnx_bytes,
            runner_factory=_make_ane_runner,
            metadata={
                "backend": "megart_apple_ane",
                "profile": config.profile.value,
                "o2o_capable": o2o_capable,
                "weight_precision": w_prec,
                "weight_blob_bytes": weight_bytes,
                "mil_text_bytes": mil_bytes,
            },
        )

    if config.target == CompileTarget.MEGART_CUDA_SM120:
        raise ConfigurationError(
            "CompileTarget.MEGART_CUDA_SM120 does not yet support CONV2D lowering in MegaRT; "
            "use CompileTarget.MEGART_CUDA_SM89 or CompileTarget.ONNX_CPU"
        )
    mk_cfg = megart.CompileConfig(target=megart.Target.CUDA_SM89, precision="fp16")
    pipeline = importlib.import_module("megart.compiler.pipeline")
    cuda_model = _densify_grouped_convs(deploy_model, torch)
    mk_exe = pipeline.compile_imported_graph(_import_cnn(cuda_model, sample), config=mk_cfg)
    plan = getattr(mk_exe, "abi_plan", None)
    if plan is None:
        raise VerificationError("MegaRT CUDA compilation failed closed: missing abi_plan")
    num_stages = int(getattr(plan, "num_stages", 0))
    spill_bytes = int(getattr(plan, "spill_hbm_bytes", -1))
    if num_stages != 1:
        raise VerificationError(
            f"Expected single-stage MegaRT persistent kernel, got {num_stages} stages"
        )
    if spill_bytes != 0:
        raise VerificationError(
            f"Expected 0 HBM spill bytes in MegaRT plan, got {spill_bytes} bytes"
        )
    weight_bytes = (
        int(plan.weight_arena.nbytes)
        if hasattr(plan, "weight_arena")
        else sum(int(p.numel()) * 2 for p in deploy_model.parameters())
    )
    onnx_bytes = export_onnx_bytes(deploy_model, config, precision=PrecisionMode.FP16)

    def _make_cuda_runner() -> tuple[BackendRunner, int, Callable[[], None]]:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
            raise ConfigurationError("The persistent CNN executable requires CUDA sm_89")
        binding = next((b for b in plan.external_bindings if b.role == "input"), None)
        if binding is None:
            raise VerificationError("MegaRT CUDA plan has no input binding")
        if plan.dtype_semantics_version == 2:
            dtype = {0: torch.float16, 1: torch.float32, 2: torch.bfloat16}[binding.dtype_code]
        elif binding.dtype_code == 0:
            dtype = torch.bfloat16 if plan.activation_dtype == "bfloat16" else torch.float16
        else:
            dtype = torch.float32

        count = math.prod(binding.shape)
        capacity = (binding.byte_size + dtype.itemsize - 1) // dtype.itemsize
        shape = (capacity,) if capacity > count else binding.shape
        in_gpu = torch.empty(shape, device="cuda", dtype=dtype)
        pixels = in_gpu
        if capacity > count:
            pixels = in_gpu[:count].view(binding.shape)
            in_gpu[count:].zero_()
        mk_sess = pipeline.prepare_cuda_executable(mk_exe).create_session()
        usage = mk_sess.memory_ledger()
        native_ws = getattr(usage, "native_workspace_bytes", getattr(usage, "native_workspace", 0))

        def _run(x_nchw: np.ndarray) -> np.ndarray:
            pixels.copy_(torch.from_numpy(np.ascontiguousarray(x_nchw)).to(dtype))
            out = mk_sess.run(in_gpu)
            return np.ascontiguousarray(torch.as_tensor(out).detach().float().cpu().numpy())

        return _run, int(native_ws), mk_sess.close

    return Executable(
        config=config,
        head_spec=spec,
        weight_bytes=weight_bytes,
        onnx_payload=onnx_bytes,
        runner_factory=_make_cuda_runner,
        metadata={
            "backend": config.target.value,
            "profile": config.profile.value,
            "o2o_capable": o2o_capable,
            "num_stages": num_stages,
            "num_tasks": int(getattr(plan, "num_tasks", 0)),
            "l2_arena_bytes": int(getattr(plan, "l2_arena_bytes", 0)),
            "spill_hbm_bytes": spill_bytes,
        },
    )
