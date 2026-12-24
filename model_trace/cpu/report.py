"""Static, per-rank estimates. No timings or device-specific assumptions."""
from html import escape
from math import prod


def analyze(run, hf, itemsize):
    n, length = run["tokens"], run["context"] + 1
    if run.get("phase") == "prefill":
        n, length = 1, run["context"] + n
    head_dim = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
    kv = 2 * hf.num_hidden_layers * n * length * hf.num_key_value_heads * head_dim * itemsize
    mac = 0
    for i, node in enumerate(run["nodes"]):
        node["index"] = i
        node["last_direct_use"] = i
        if node["op"] in ("aten.mm.default", "model_trace.grouped_mm.default"):
            node["matmul_flops"] = 2 * prod(node["output"]["shape"]) * node["inputs"][0]["tensor"]["shape"][-1]
            mac += node["matmul_flops"]
    # Node lifetime, not an allocator lifetime (views can alias storage).
    by_id = {}
    for node in run["nodes"]:
        for edge in node["inputs"]:
            by_id[edge["id"]]["last_direct_use"] = node["index"]
        by_id[node["id"]] = node
    payload = 0
    if run["route"]:
        rank = run["rank"]
        route = run["route"]
        # Dispatch sends outgoing copies; combine sends received copies back.
        remote = sum(sum(route[k]) - route[k][rank] for k in ("send", "receive"))
        layers = sum(x["op"] == "model_trace.dispatch.default" for x in run["nodes"])
        payload = remote * hf.hidden_size * itemsize * layers
    run["estimates"] = dict(matmul_flops=mac, logical_kv_bytes=kv,
                            remote_activation_send_bytes=payload)


def render(data):
    def shapes(edges):
        return " · ".join("×".join(map(str, v["shape"])) + " " + v["dtype"]
                          for v in edges if isinstance(v, dict))

    summary, details = [], []
    for run in data["runs"]:
        est = run["estimates"]
        label = f'EP{run["ep"]} / DP{run["dp"]} · {run["tokens"]} tokens'
        summary.append(f'<tr><td>{label}</td><td>{run["global_batch"]}</td>'
                       f'<td>{len(run["nodes"])}</td><td>{est["matmul_flops"]/1e6:,.2f}</td>'
                       f'<td>{run["parameter_bytes"]/2**20:.2f}</td>'
                       f'<td>{est["logical_kv_bytes"]/2**20:.2f}</td>'
                       f'<td>{est["remote_activation_send_bytes"]/1024:,.1f}</td></tr>')
        details.append(f'<details><summary>{label} · 查看执行顺序和依赖</summary>')
        if run["route"]:
            details.append(f'<p>本地各专家收到的 token 副本数（每层） {run["route"]["expert_tokens"]}</p>')
        details.append('<table><tr><th>序号</th><th>节点</th><th>操作</th><th>输入</th><th>输出</th><th>依赖</th></tr>')
        for node in run["nodes"]:
            color = "sim" if node["origin"] == "synthetic_ep" else "fx"
            out = node["output"]
            values = [node["index"], node["id"], node["op"], shapes(e["tensor"] for e in node["inputs"]),
                      shapes(out if isinstance(out, list) else [out]), ", ".join(node["deps"])]
            details.append(f'<tr class="{color}">' + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>")
        details.append("</table></details>")
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>ModelTrace · Forward</title>
<style>body{{font:16px/1.65 system-ui;color:#183850;background:#f3f7fa;margin:4%}}
table{{width:100%;background:white;border-collapse:collapse;font-size:14px}}
td,th{{padding:10px;border-bottom:1px solid #dce6ef;text-align:left;overflow-wrap:anywhere}}
th{{background:#153650;color:white}}summary{{font-weight:bold;cursor:pointer;padding:16px 0}}
.sim{{background:#fff0d8}}small{{color:#00776b;font-weight:bold}}details table{{table-layout:fixed}}
details th:first-child{{width:4%}}</style>
<small>MODELTRACE　/　CPU FAKE FORWARD　/　vLLM {escape(data["vllm"])}</small>
<h1>{escape(data["model"])} · 静态前向分析</h1>
<p>Rank {run["rank"]}　·　已有上下文 {run["context"]} tokens　·　每序列追加 1 token　·　仅模型主干</p>
<table><tr><th>逻辑配置 / 本地输入</th><th>全局 BS</th><th>FX 节点</th><th>矩阵乘 MFLOP</th>
<th>权重 MiB</th><th>逻辑 KV MiB</th><th>跨卡发送 KiB</th></tr>{''.join(summary)}</table>
<p>矩阵乘只计 mm 和模拟 grouped_mm，乘加计 2 次。KV 按全长稠密缓存估算。发送量为各层分发和汇合的远端激活副本，不含元数据及协议开销。</p>
<p>浅橙色为模拟节点，采用循环路由。其他节点来自 CPU FakeTensor 抓图。表中没有设备实测时延、峰值显存或加速比。</p>
{''.join(details)}</html>"""
