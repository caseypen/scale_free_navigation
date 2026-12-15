"""Typeset the Chinese lab brief using the portable CSVs and replay traces.

Optional rendering dependencies: pip install markdown playwright, plus a local
Chromium executable and Noto CJK fonts. No external resources are loaded.
"""

import argparse
import csv
import json
import math
import re
import shutil
from html import escape
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

REPORT = Path("reports/simulation_study")
TEAL = "#00796e"
NAVY = "#254b61"
ORANGE = "#bd4e2b"


def records(root, name, keys):
    with (root / "tables" / (name + ".csv")).open() as f:
        return {tuple(r[k] for k in keys): r for r in csv.DictReader(f)}


def text(x, y, s, color=NAVY, size=14, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>'


def figure(title, svg, caption):
    return f"<figure><b>{title}</b>{svg}<figcaption>{caption}</figcaption></figure>"


def paired_chart(pairs):
    rows = [
        (
            "学生 · 大预算冷启动",
            "distill_pooled_s1_gate",
            "strict",
            "320",
            "swept_clear",
        ),
        (
            "学生 · 解析门控",
            "distill_pooled_s1_gate",
            "strict",
            "field_gate",
            "swept_clear",
        ),
        ("学生 · 教师", "distill_pooled_s1_gate", "strict", "teacher", "swept_clear"),
        ("学生在岔路 · 冷启动", "distill_fork_s1_gate", "strict", "320", "swept_clear"),
        (
            "学生在岔路 · 解析门控",
            "distill_fork_s1_gate",
            "strict",
            "field_gate",
            "swept_clear",
        ),
        (
            "原门控在磁仿真 · 解析",
            "mag_dynamic_goal",
            "s1_gate",
            "field_gate",
            "success",
        ),
        ("原门控在 Dyna · 冷启动", "dynabarn", "s1_gate", "cold", "success"),
    ]
    svg = '<svg viewBox="0 0 680 281">'

    def x(v):
        return 380 + v * 5.5

    for i in range(-30, 31, 10):
        col = "#7c8d92" if i == 0 else "#d8e4e2"
        svg += f'<path d="M{x(i)} 9 v236" stroke="{col}"/>' + text(
            x(i), 269, str(i), size=13, anchor="middle"
        )
    for j, (label, p, a, b, key) in enumerate(rows):
        y = 26 + j * 34
        r = pairs[p, a, b]
        v, lo, hi = [100 * float(r[key + k]) for k in ("", "_lo", "_hi")]
        c = TEAL if lo > 0 else ORANGE if hi < 0 else NAVY
        svg += text(0, y + 5, label, size=14)
        svg += f'<path d="M{x(lo)} {y} H{x(hi)}" stroke="{c}" stroke-width="3" stroke-linecap="round"/><circle cx="{x(v)}" cy="{y}" r="5" fill="{c}"/>'
        svg += text(673, y + 5, f"{v:+.1f}", color=c, size=16, anchor="end")
    return figure(
        "同场景配对差　｜　左列中点前的方法减去其后的基线，单位为百分点",
        svg + "</svg>",
        "横线为 95% 聚类区间。前五行用全程净空到达率，学生均带门控。末两行是原版门控 Flow 在磁移动目标和 DynaBARN 上的迁移表现，使用各自的到达标准。",
    )


def bars(cond, panel, items, caption, key="success", title="到达率"):
    svg = f'<svg viewBox="0 0 685 {34 * len(items) + 10}">'
    for i, (label, name) in enumerate(items):
        y = 9 + i * 34
        val = float(cond[panel, name][key])
        c = TEAL if i in (0, len(items) - 1) else NAVY
        svg += text(0, y + 15, label, size=14)
        svg += f'<rect x="205" y="{y}" width="400" height="15" rx="2" fill="#dee8e6"/><rect x="205" y="{y}" width="{400 * val}" height="15" rx="2" fill="{c}"/>'
        svg += text(678, y + 14, f"{100 * val:.1f}%", color=c, size=15, anchor="end")
    return figure(title, svg + "</svg>", caption)


def braking_chart(root):
    item = json.loads((root / "source_data/braking_grid.json").read_text())
    svg = '<svg viewBox="0 0 680 184">'
    for p, f in enumerate(item["frames"]):
        left = 27 + 225 * p
        svg += text(left + 85, 17, f"第 {f['step']} 步", anchor="middle")
        for i, row in enumerate(f["braking"]):
            for j, z in enumerate(row):
                x, y = left + 17 * j, 123 - 17 * i
                color = TEAL if z > math.tanh(0.055 / 0.15) else ORANGE
                opacity = 0.32 + 0.62 * min(1, abs(z - math.tanh(0.055 / 0.15)))
                svg += f'<rect x="{x - 8}" y="{y - 8}" width="16" height="16" rx="1" fill="{color}" opacity="{opacity:.2f}"/>'
        v, w = f["action"]
        svg += f'<circle cx="{left + 85 * (w + 1):.2f}" cy="{123 - 85 * v:.2f}" r="5.5" fill="#162e44" stroke="white" stroke-width="2"/>'
        for x, val in ((0, "−1"), (85, "0"), (170, "1")):
            svg += text(left + x, 148, val, size=12, anchor="middle")
        svg += text(left - 13, 42, "1", size=12, anchor="end")
        svg += text(left - 13, 127, "0", size=12, anchor="end")
    svg += text(
        340,
        176,
        "横轴为归一化角速度指令，纵轴为归一化前进指令",
        size=13,
        anchor="middle",
    )
    return figure(
        "网络实际看到的制动余量　｜　同一弯道，三个时刻",
        svg + "</svg>",
        f"示范编号 {item['episode']}，种子 {item['seed']}。绿色为预测余量超过 0.055L 的格点，橙色为其余格点。黑点是教师最终执行的动作，可能来自规划器。每格是对一条备选指令的预测，不代表实测安全概率。",
    )


def topdown(case):
    outcome = {"collision": "碰撞", "success": "到达"}
    svg = '<svg viewBox="0 0 680 198">'
    when = min(r["steps"] for r in case["runs"]) - 1
    for i, r in enumerate(case["runs"]):

        def xy(p):
            return (
                round((p[0] + 0.3) * 31.5 + i * 342, 2),
                round(32 + (6.75 - p[1]) * 31.5, 2),
            )

        def pts(group):
            return " ".join(f"{a},{b}" for a, b in map(xy, group))

        f = r["frames"][when]
        svg += text(
            8 + i * 342,
            19,
            r["name"] + "　" + outcome[r["outcome"]],
            TEAL if r["outcome"] == "success" else ORANGE,
        )
        for poly in r["fixed"]:
            svg += f'<polygon points="{pts(poly)}" fill="#476476"/>'
        route = [v["xy"] for v in r["frames"]]
        svg += f'<polyline points="{pts(route)}" fill="none" stroke="#7b9296" stroke-width="1.3" stroke-dasharray="3,3"/>'
        svg += f'<polyline points="{pts(route[: when + 1])}" fill="none" stroke="{TEAL}" stroke-width="2.2"/>'
        for poly in f["movers"]:
            svg += f'<polygon points="{pts(poly)}" fill="{ORANGE}"/>'
        svg += f'<polygon points="{pts(f["robot"])}" fill="#339e908e" stroke="{TEAL}"/>'
        x, y = xy(r["target"])
        svg += f'<circle cx="{x}" cy="{y}" r="11" fill="none" stroke="{TEAL}"/><circle cx="{x}" cy="{y}" r="3" fill="{TEAL}"/>'
    return figure(
        f"分岔实录　｜　仿真种子 {case['seed']}，第 {when} 步",
        svg + "</svg>",
        "同一时刻的实际车身和轨迹，虚线表示后续路径。按日志顺序取该结果组合的首例。另一方向的首例也在离线回放中保留。",
    )


def html(md):
    # In the PDF the linked materials are adjacent files in the bundle.
    return markdown.markdown(
        re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md), extensions=["tables"]
    )


def page(i, total, label, title, body, small=""):
    return f'''<article class="{small}"><header><span>跨尺度导航研究　 /　 仿真阶段</span><b>{label}</b></header>
    <main><h1>{title}</h1>{body}</main>
    <footer><span>2026.12.13　　IR-SIM　/　DynaBARN　/　MagRobotNavGym</span><b>{i:02d}　/　{total:02d}</b></footer></article>'''


STYLE = """
@page{size:A4;margin:0}
*{box-sizing:border-box}
.metrics{display:grid;grid-template-columns:1.35fr 1fr 1fr;gap:12px;margin:22px 0;font-size:12px}.metrics span{border-top:1px solid #a3bcba;padding-top:9px}
.metrics strong{display:block;font-size:29px;line-height:1.3;padding-bottom:6px}.small h3{margin:12px 0 5px}
body{margin:0;background:#e6eae9;color:#153448;font:15.2px/1.69 "Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
article{width:210mm;height:297mm;position:relative;margin:0 auto;padding:14mm 16mm 13mm;background:white;break-after:page}
article:last-child{break-after:auto}header,footer{display:flex;align-items:center;justify-content:space-between;color:#55707b;font-size:12px;letter-spacing:.6px}
header{border-top:4px solid #12665f;padding-top:10px}footer{position:absolute;bottom:11mm;left:16mm;right:16mm;padding-top:9px;border-top:1px solid #c2cecc;font-size:11px}
main{margin-top:22px}h1{color:#112f42;margin:0 0 17px;font:700 29px/1.35 "Noto Serif CJK SC",serif}
h2,h3{font-size:18px;margin:19px 0 8px;color:#00685e}
p{margin:9px 0}strong,b{color:#04685f}small,figcaption{color:#58717a;font-size:12.3px;line-height:1.6;display:block}
table{width:100%;border-collapse:collapse;margin:15px 0 19px;font-size:13px;line-height:1.5}
thead{background:#193c50;color:white}td,th{padding:8px 8px;text-align:left;border-bottom:1px solid #dbe4e2}
tr:nth-child(even){background:#f1f6f5}td:not(:first-child),th:not(:first-child){text-align:right}
figure{margin:17px 0;padding:13px 17px;background:#f4f7f6;border:1px solid #dde6e3;border-radius:6px}
figure b{display:block;margin-bottom:7px;font-size:14px}svg{display:block;width:100%}figcaption{padding-top:5px}
.hero h1{font-size:37px;margin-top:26px}.hero p{font-size:16px}.key{padding:13px 18px;background:#eef5f4;border-left:4px solid #08786d;margin:18px 0}
.key p{margin:0}.small{font-size:14px;line-height:1.63}article:nth-child(2) figure{padding:8px 15px}article:nth-child(2) svg{max-height:145px}.small table{font-size:12.2px}.small td,.small th{padding:6px}
ul,ol{padding-left:21px}li{margin:7px 0}.meeting td,.meeting th{text-align:left}code{overflow-wrap:anywhere}
@media screen{article{margin:18px auto;box-shadow:0 8px 32px #182e3f1e}}
"""


def build(root):
    cond = records(root, "conditions", ("panel", "method"))
    pairs = records(root, "contrasts", ("panel", "method", "reference"))
    traces = json.loads((root / "source_data/traces.json").read_text())
    raw = (root / "FINISHING_REPORT_ZH.md").read_text()
    sections = raw.split("\n## ")
    intro = sections[0].split("\n\n")[2]
    pages = []
    pages.append(
        (
            "研究判断",
            "学习控制在什么条件下有用？",
            html(intro)
            + '<div class="metrics"><span><strong>+17.4</strong>相对冷启动的增益（百分点）</span><span><strong>3.59 ms</strong>单核学生控制器均值</span><span><strong>−40.6%</strong>相对教师的平均耗时</span></div>'
            + paired_chart(pairs)
            + '<div class="key">只给定过去的观测和实测驱动能力，能否预判什么时候直接执行学习动作，什么时候需要重新规划？验证时同时报告净空、到达率和计算代价。</div>'
            + "<small>讨论稿 · 仅含仿真。L 为机器人参考体长，V 为参考速度，T* = L/V。门控表示先检查动作的预测余量，必要时再调用模型预测路径积分控制器（MPPI）。</small>",
            "hero",
        )
    )
    for i, section in enumerate(sections[1:], 1):
        first, body = section.split("\n", 1)
        title = first.split("　", 1)[-1]
        if i == 1:
            body = html(body) + topdown(traces[0])
        elif i == 2:
            mechanisms, learning = body.split("### 从执行过的动作中学习")
            chart = bars(
                cond,
                "repx_exact_tracked_896_s1",
                [
                    ("完整输入", "none"),
                    ("无制动通道", "backup"),
                    ("无极坐标分支", "polar"),
                    ("仅保留制动通道及上下文", "keep_backup"),
                ],
                "辅助量均保留。极坐标来自远近距离和径向、切向速度。仅保留制动通道的模型还可读取极坐标。",
                title="同样训练预算下的跟踪交叉到达率",
            )
            pages.append(("学习机制", title, html(mechanisms) + chart, "small"))
            learned, channel = learning.split("### 让网络直接读取制动可行性")
            pages.append(
                (
                    "闭环蒸馏",
                    "从执行过的动作中学习",
                    html(learned)
                    + bars(
                        cond,
                        "distill_pooled_s1_gate",
                        [
                            ("大预算冷启动", "320"),
                            ("解析提案加门控", "field_gate"),
                            ("教师加门控", "teacher"),
                            ("蒸馏学生加门控", "strict"),
                        ],
                        "同一批 288 个转弯布局。学生和教师之间的差值区间包含零，学生的控制器平均耗时较低。",
                        key="swept_clear",
                        title="全程确认净空的到达率",
                    ),
                    "small",
                )
            )
            title = "让网络直接读取制动可行性"
            body = html(channel) + braking_chart(root)

        elif i == 3:
            body = html(body)
        elif i == 4:
            body = html(body)
        elif i == 5:
            body = html(body) + bars(
                cond,
                "traffic_bc_gate_sync_4",
                [
                    ("无保护", "none"),
                    ("让行规则", "yield"),
                    ("匀速预测停车", "cv_stop"),
                    ("固定扩张", "fixed"),
                    ("横向误差包络", "tube"),
                ],
                "每种方法 480 个冲突条件。固定扩张达到了接近的结果，仍需单独比较时间与空路干预率。",
                title="4 周期感知延迟下的到达率　｜　同步切入，BC",
            )
        elif i == 6:
            body = html(body)

        else:
            brief = (root / "ZHOU_BRIEF_ZH.md").read_text()
            body = html(body) + html(
                "## 希望会后确定的三件事"
                + brief.split("## 希望会后确定的三件事")[1].split("## 稿件取舍")[0]
            )
        label = (
            "主要复验",
            "学习机制",
            "几何审计",
            "跨平台检验",
            "风险与感知",
            "动力学与算力",
            "复核与实机设计",
        )[i - 1]
        pages.append((label, title, body, "small meeting" if i == 7 else "small"))
    doc = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>跨尺度局部导航研究报告</title><style>'
        + STYLE
        + "</style><body>"
    )
    return (
        doc
        + "".join(page(i, len(pages), *p) for i, p in enumerate(pages, 1))
        + "</body></html>"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=REPORT)
    p.add_argument("--out", type=Path, default=REPORT / "STUDY_ZH.pdf")
    args = p.parse_args()
    doc = build(args.root)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=shutil.which("google-chrome") or shutil.which("chromium")
        )
        tab = browser.new_page()
        tab.emulate_media(media="print")
        tab.set_content(doc)
        tab.evaluate("document.fonts.ready")
        slack = tab.evaluate(
            """Array.from(document.querySelectorAll('article')).map(a=>Math.floor(a.querySelector('footer').getBoundingClientRect().top-a.querySelector('main').getBoundingClientRect().bottom))"""
        )
        print("Page clearance (px)", slack)
        if min(slack) < 8:
            raise ValueError("Overflow")
        tab.pdf(path=str(args.out), print_background=True, prefer_css_page_size=True)
        browser.close()


if __name__ == "__main__":
    main()
