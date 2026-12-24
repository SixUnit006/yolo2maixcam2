from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import onnx

from core.config import default_dst_perm


def _shape_dims(value_info: Any) -> list[Any]:
    dims = []
    for d in value_info.type.tensor_type.shape.dim:
        if d.HasField("dim_value"):
            dims.append(int(d.dim_value))
        elif d.dim_param:
            dims.append(str(d.dim_param))
        else:
            dims.append("?")
    return dims


def _shape_text(dims: list[Any]) -> str:
    return "[" + ", ".join(str(x) for x in dims) + "]"


def load_model_with_shapes(path: str | Path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"ONNX 文件不存在: {p}")
    model = onnx.load(str(p))
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:
        pass
    return model


def tensor_map(model: Any) -> dict[str, list[Any]]:
    result: dict[str, list[Any]] = {}
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        try:
            dims = _shape_dims(vi)
            if dims:
                result[vi.name] = dims
        except Exception:
            continue
    return result


def inspect_onnx(path: str | Path, preferred_names: list[str] | None = None) -> dict[str, Any]:
    model = load_model_with_shapes(path)
    tensors = tensor_map(model)
    inputs = [{"name": i.name, "shape": tensors.get(i.name, _shape_dims(i))} for i in model.graph.input]
    graph_outputs = [{"name": o.name, "shape": tensors.get(o.name, _shape_dims(o))} for o in model.graph.output]
    graph_output_names = {x["name"] for x in graph_outputs}
    preferred = set(preferred_names or [])
    pref_order = {name: i for i, name in enumerate(preferred_names or [])}

    producers: dict[str, tuple[int, str]] = {}
    for idx, node in enumerate(model.graph.node):
        for out in node.output:
            producers[out] = (idx, node.op_type)
    total_nodes = len(model.graph.node)
    candidates = []
    for name, dims in tensors.items():
        idx, op = producers.get(name, (-1, "GraphInput"))
        is_graph_out = name in graph_output_names
        is_late = idx >= max(0, int(total_nodes * 0.62)) and len(dims) >= 3
        is_preferred = name in preferred
        if not (is_graph_out or is_late or is_preferred):
            continue
        recommended = is_preferred
        score = (0, pref_order[name]) if is_preferred else (1 if is_graph_out else 2, -idx)
        candidates.append({
            "name": name,
            "shape": dims,
            "shape_text": _shape_text(dims),
            "rank": len(dims),
            "producer": op,
            "op_index": idx,
            "is_graph_output": is_graph_out,
            "recommended": recommended,
            "default_perm": default_dst_perm(len(dims), name),
            "_score": score,
        })
    candidates.sort(key=lambda x: x["_score"])
    for c in candidates:
        c.pop("_score", None)
    return {
        "path": str(Path(path).resolve()),
        "inputs": inputs,
        "graph_outputs": graph_outputs,
        "candidates": candidates,
        "node_count": total_nodes,
        "tensor_count": len(tensors),
    }


def validate_for_extract(onnx_path: str | Path, input_names: list[str], output_nodes: list[list[Any]]) -> dict[str, Any]:
    model = load_model_with_shapes(onnx_path)
    tensors = tensor_map(model)
    all_names = set(tensors.keys())
    for node in model.graph.node:
        all_names.update(x for x in node.output if x)

    errors: list[str] = []
    input_infos = []
    for name in input_names:
        if name not in all_names:
            errors.append(f"输入节点不存在于 ONNX: {name}")
        input_infos.append({"name": name, "shape": tensors.get(name, [])})

    output_infos = []
    seen = set()
    for item in output_nodes:
        if len(item) != 2:
            errors.append(f"输出节点格式错误: {item}")
            continue
        name, perm = str(item[0]).strip(), [int(x) for x in item[1]]
        dims = tensors.get(name, [])
        if name not in all_names:
            errors.append(f"输出张量不存在于 ONNX: {name}")
        if not perm or sorted(perm) != list(range(len(perm))):
            errors.append(f"dst_perm={perm} 不是合法排列（节点 {name}）")
        elif dims and len(perm) != len(dims):
            errors.append(f"节点 {name} 的 shape={_shape_text(dims)}（rank={len(dims)}），但 dst_perm={perm} 长度为 {len(perm)}")
        if name in seen:
            errors.append(f"输出张量重复: {name}")
        seen.add(name)
        output_infos.append({"name": name, "perm": perm, "shape": dims, "shape_text": _shape_text(dims) if dims else "?"})

    return {"ok": not errors, "errors": errors, "inputs": input_infos, "outputs": output_infos}


def extract_model_checked(onnx_path: str | Path, output_path: str | Path, input_names: list[str], output_nodes: list[list[Any]]) -> dict[str, Any]:
    check = validate_for_extract(onnx_path, input_names, output_nodes)
    if not check["ok"]:
        raise ValueError("ONNX 节点预检未通过：\n- " + "\n- ".join(check["errors"]))
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.onnx")
    onnx.utils.extract_model(str(onnx_path), str(tmp), list(input_names), [n for n, _ in output_nodes])
    extracted = onnx.load(str(tmp))
    expected = [n for n, _ in output_nodes]
    actual = [o.name for o in extracted.graph.output]
    missing = [n for n in expected if n not in actual]
    if missing:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"裁剪后输出校验失败，缺少: {missing}")
    os_replace = getattr(__import__("os"), "replace")
    os_replace(tmp, dst)
    check["extracted_path"] = str(dst.resolve())
    check["graph_outputs"] = actual
    return check


def find_netron_command() -> list[str] | None:
    exe = shutil.which("netron")
    if exe:
        return [exe]
    return None
