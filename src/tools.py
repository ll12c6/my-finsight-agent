"""Agent 工具：安全计算器 + 数字溯源校验。

为什么要计算器？大模型做多步算术（如复合增长率）经常算错，这叫"计算幻觉"。
正确做法：让模型只负责"列式子"，由 Python 精确计算。
"""
import ast
import operator
import re

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
}


def safe_calc(expression: str) -> float:
    """只允许 数字 + - * / ** 括号 的表达式；不用 eval，防止模型输出恶意代码被执行。"""
    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"不允许的表达式：{ast.dump(node)[:60]}")

    return float(_eval(ast.parse(expression.strip(), mode="eval")))


NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers_in(text: str) -> list[float]:
    return [float(x) for x in NUM.findall(text.replace(",", ""))]


def ungrounded_numbers(answer: str, evidence: str, calc_result=None, tol: float = 0.01) -> list[float]:
    """找出答案里"既不在检索资料里、也不是计算结果"的数字 —— 这些就是疑似幻觉。
    年份(1900-2100)和很小的整数(序号如"图表1")忽略；允许 1% 相对误差（四舍五入）。"""
    allowed = numbers_in(evidence)
    if calc_result is not None:
        allowed += [calc_result, calc_result * 100]
        if "%" in answer:
            allowed.append(100.0)  # 百分比公式里的换算系数，不是报告中的新事实
    bad = []
    for x in numbers_in(answer):
        if 1900 <= x <= 2100 or (x == int(x) and x < 10):
            continue
        if not any(abs(x - a) <= tol * max(abs(a), 1e-9) + 0.051 for a in allowed):
            bad.append(x)
    return bad
