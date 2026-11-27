#!/usr/bin/env python3
"""
i18n 检查脚本：确保 docs/web 中所有用户可见的英文都有对应的中文翻译。

运行方式（项目根目录）: python scripts/check_i18n.py

检查范围：
- index.html: 含 data-i18n-en 的元素必须有 data-i18n-zh，两者数量一致
- docs.js: T.en 与 T.zh 的 key 一一对应；ID_MAP/ID_HTML_MAP 的 key 均在 T 中
- docs.js: NAV_SECTIONS 中 group、label、toc 均为 {en, zh} 结构
- app.js: UI_TEXT、ENV_LABELS、FIELD_LABELS、METRIC_LABELS 等双语对象 en/zh 成对
- app.js: EXPLORER_FORMULAS 各环境 notes.en 与 notes.zh 数组长度一致
- app.js: DOC_SECTIONS 嵌套结构中所有 {en, zh} 叶子均成对
- web_dashboard.py: 每个 _t(en, zh) 调用均提供非空 en 和 zh

不检查（保持英文即可）：
- 代码片段、函数名、变量名、类名
- 文件路径（如 agents/classical.py）
- 算法/技术专名（如 LinUCB、Thompson Sampling，中英可同）
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_WEB = PROJECT_ROOT / "docs" / "web"


def check_index_html_orphan_english() -> list[str]:
    """Check index.html: elements that display user-facing text must have id (for ID_MAP) or data-i18n."""
    issues = []
    html = (DOCS_WEB / "index.html").read_text(encoding="utf-8")
    content = (DOCS_WEB / "docs.js").read_text(encoding="utf-8")
    id_map_ids = set()
    for map_name in ["ID_MAP", "ID_HTML_MAP"]:
        idx = content.find(f"{map_name} = {{")
        if idx < 0:
            continue
        block = content[idx : idx + 6000]
        for m in re.finditer(r'"([a-zA-Z0-9_-]+)"\s*:', block):
            id_map_ids.add(m.group(1))
    # stat-label must have id in ID_MAP
    for m in re.finditer(r'<span[^>]*class="[^"]*stat-label[^"]*"[^>]*>([^<]+)</span>', html):
        tag = m.group(0)
        if 'id="' not in tag and "id='" not in tag:
            issues.append(f"[index.html] stat-label has no id (orphan): ...{tag[:70]}...")
        elif 'id="' in tag:
            id_m = re.search(r'id="([^"]+)"', tag)
            if id_m and id_m.group(1) not in id_map_ids:
                issues.append(f"[index.html] stat-label id '{id_m.group(1)}' not in ID_MAP")
    # Quick Start steps 1-5: each step-body's first <p> must have id stepN-body
    for n in range(1, 6):
        pat = rf'id="step{n}-title"[^>]*>.*?</strong>\s*<p([^>]*)>'
        m = re.search(pat, html, re.DOTALL)
        if m:
            p_attrs = m.group(1)
            if f'id="step{n}-body"' not in p_attrs and f"id='step{n}-body'" not in p_attrs:
                issues.append(
                    f"[index.html] Quick Start step{n} body <p> missing id='step{n}-body'"
                )
        else:
            issues.append(f"[index.html] Quick Start step{n}-title not found")
    return issues


def check_index_html() -> list[str]:
    """Check index.html: data-i18n-en and data-i18n-zh must appear in pairs."""
    issues = []
    html = (DOCS_WEB / "index.html").read_text(encoding="utf-8")

    # Find elements with data-i18n-en or data-i18n-zh
    en_pattern = re.compile(r'data-i18n-en="([^"]*)"')
    zh_pattern = re.compile(r'data-i18n-zh="([^"]*)"')

    for m in re.finditer(r'<[^>]+data-i18n-(?:en|zh)="[^"]*"[^>]*>', html):
        tag = m.group(0)
        has_en = "data-i18n-en=" in tag or "data-i18n-En=" in tag
        has_zh = "data-i18n-zh=" in tag or "data-i18n-Zh=" in tag
        if not has_en:
            issues.append(f"[index.html] Missing data-i18n-en: ...{tag[:80]}...")
        if not has_zh:
            issues.append(f"[index.html] Missing data-i18n-zh: ...{tag[:80]}...")

    # Alternative: find attributes and group by approximate element
    en_matches = list(en_pattern.finditer(html))
    zh_matches = list(zh_pattern.finditer(html))
    # Count should be equal for paired usage (each element has both)
    if len(en_matches) != len(zh_matches):
        issues.append(
            f"[index.html] Mismatch: {len(en_matches)} data-i18n-en vs "
            f"{len(zh_matches)} data-i18n-zh. Check for unpaired attributes."
        )

    return issues


def _extract_block_after_key(block: str, key: str) -> str | None:
    """Find key: { ... } in block, return inner content. Handles nesting."""
    pattern = rf"\b{re.escape(key)}\s*:\s*\{{"
    m = re.search(pattern, block)
    if not m:
        return None
    start = m.end()
    depth = 1
    i = start
    in_str = False
    q = None
    while i < len(block) and depth > 0:
        c = block[i]
        if not in_str:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c in "\"'":
                in_str = True
                q = c
        else:
            if c == "\\":
                i += 1
            elif c == q:
                in_str = False
        i += 1
    return block[start : i - 1]


def _object_keys(block: str) -> set[str]:
    """Extract top-level keys from JS object block { key: val, ... } or key: val, ... (inner content)."""
    keys = set()
    depth = 0
    i = 0
    # If block is inner content (no leading {), we are at "depth 1"
    if block.strip() and block.strip()[0] != "{":
        depth = 1
    while i < len(block):
        if block[i : i + 2] == "/*":
            end = block.find("*/", i + 2)
            if end >= 0:
                i = end + 2
                continue
        if block[i] == "{":
            depth += 1
            i += 1
            continue
        if block[i] == "}":
            depth -= 1
            i += 1
            continue
        if block[i] in "\"'":
            q = block[i]
            i += 1
            while i < len(block) and block[i] != q:
                if block[i] == "\\":
                    i += 1
                i += 1
            if i < len(block):
                i += 1
            continue
        if depth >= 1:
            km = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*:", block[i:])
            if km:
                keys.add(km.group(1))
                i += len(km.group(0))
                continue
        i += 1
    return keys


def _extract_top_object(content: str, var_name: str) -> str | None:
    """Extract the {...} body of const VAR = {...}."""
    pattern = rf"\bconst\s+{re.escape(var_name)}\s*=\s*\{{"
    m = re.search(pattern, content)
    if not m:
        return None
    start = m.end()
    depth = 1
    i = start
    in_str = False
    q = None
    while i < len(content) and depth > 0:
        c = content[i]
        if not in_str:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c in "\"'":
                in_str = True
                q = c
        else:
            if c == "\\":
                i += 1
            elif c == q:
                in_str = False
        i += 1
    return content[start : i - 1]


def extract_id_map_keys(content: str) -> set[str]:
    """Extract values (T keys) from ID_MAP and ID_HTML_MAP."""
    keys = set()
    for map_name in ["ID_MAP", "ID_HTML_MAP"]:
        pattern = rf"{re.escape(map_name)}\s*=\s*{{"
        m = re.search(pattern, content)
        if not m:
            continue
        start = m.end()
        depth = 1
        i = start
        while i < len(content) and depth > 0:
            c = content[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == "," and depth == 1:
                pass
            i += 1
        block = content[start : i - 1]
        for vm in re.finditer(r'["\']([^"\']+)["\']\s*:\s*["\']?([a-zA-Z0-9_]+)', block):
            keys.add(vm.group(2))
    return keys


def check_docs_js() -> list[str]:
    """Check docs.js: T.en and T.zh must have matching keys; ID_MAP keys must exist in T."""
    issues = []
    content = (DOCS_WEB / "docs.js").read_text(encoding="utf-8")

    top = _extract_top_object(content, "T")
    if not top:
        issues.append("[docs.js] Could not parse T object.")
        return issues
    en_block = _extract_block_after_key(top, "en")
    zh_block = _extract_block_after_key(top, "zh")
    en_keys = _object_keys(en_block) if en_block else set()
    zh_keys = _object_keys(zh_block) if zh_block else set()

    if not en_keys and not zh_keys:
        issues.append("[docs.js] Could not parse T.en / T.zh blocks.")
        return issues

    only_en = en_keys - zh_keys
    only_zh = zh_keys - en_keys
    if only_en:
        issues.append(
            f"[docs.js] Keys in T.en but missing in T.zh: {sorted(only_en)[:20]}{'...' if len(only_en) > 20 else ''}"
        )
    if only_zh:
        issues.append(
            f"[docs.js] Keys in T.zh but missing in T.en: {sorted(only_zh)[:20]}{'...' if len(only_zh) > 20 else ''}"
        )

    id_keys = extract_id_map_keys(content)
    all_t_keys = en_keys | zh_keys
    missing_in_t = id_keys - all_t_keys
    if missing_in_t:
        issues.append(f"[docs.js] ID_MAP/ID_HTML_MAP keys not in T: {sorted(missing_in_t)}")

    return issues


def _check_bilingual_obj(obj: dict, path: str, issues: list[str]) -> None:
    """Recursively check that objects with en/zh have both keys."""
    if not isinstance(obj, dict):
        return
    if "en" in obj or "zh" in obj:
        if "en" not in obj:
            issues.append(f"[{path}] has zh but missing en")
        if "zh" not in obj:
            issues.append(f"[{path}] has en but missing zh")
        return
    for k, v in obj.items():
        if isinstance(v, dict):
            _check_bilingual_obj(v, f"{path}.{k}", issues)
        elif isinstance(v, list):
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    _check_bilingual_obj(item, f"{path}.{k}[{i}]", issues)


def check_docs_nav_sections() -> list[str]:
    """Check docs.js: NAV_SECTIONS each group/item has {en, zh} for group, label, toc."""
    issues = []
    content = (DOCS_WEB / "docs.js").read_text(encoding="utf-8")
    # NAV_SECTIONS is an array; we parse it loosely
    m = re.search(r"const\s+NAV_SECTIONS\s*=\s*\[", content)
    if not m:
        return issues
    start = m.end()
    depth = 1
    i = start
    in_str = False
    q = None
    while i < len(content) and depth > 0:
        c = content[i]
        if not in_str:
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
            elif c in "\"'":
                in_str = True
                q = c
        else:
            if c == "\\":
                i += 1
            elif c == q:
                in_str = False
        i += 1
    block = content[start : i - 1]
    # Find group: { en: , zh: } and items: [ { label: { en, zh }, toc: { en, zh } } ]
    for g_m in re.finditer(r"group\s*:\s*\{([^}]+)\}", block):
        sub = g_m.group(1)
        if not re.search(r"\ben\s*:", sub) or not re.search(r"\bzh\s*:", sub):
            issues.append("[docs.js] NAV_SECTIONS.group missing en or zh")
            break
    for item_m in re.finditer(r"label\s*:\s*\{([^}]+)\}", block):
        sub = item_m.group(1)
        if not re.search(r"\ben\s*:", sub) or not re.search(r"\bzh\s*:", sub):
            issues.append("[docs.js] NAV_SECTIONS.items[].label missing en or zh")
            break
    for toc_m in re.finditer(r"toc\s*:\s*\{([^}]+)\}", block):
        sub = toc_m.group(1)
        if not re.search(r"\ben\s*:", sub) or not re.search(r"\bzh\s*:", sub):
            issues.append("[docs.js] NAV_SECTIONS.items[].toc missing en or zh")
            break
    return issues


def check_app_js_ui_text() -> list[str]:
    """Check app.js: UI_TEXT.en and UI_TEXT.zh must have matching keys."""
    issues = []
    content = (DOCS_WEB / "app.js").read_text(encoding="utf-8")

    top = _extract_top_object(content, "UI_TEXT")
    if not top:
        issues.append("[app.js] Could not parse UI_TEXT object.")
        return issues
    en_block = _extract_block_after_key(top, "en")
    zh_block = _extract_block_after_key(top, "zh")
    en_keys = _object_keys(en_block) if en_block else set()
    zh_keys = _object_keys(zh_block) if zh_block else set()

    if not en_keys and not zh_keys:
        issues.append("[app.js] Could not parse UI_TEXT.en / UI_TEXT.zh.")
        return issues

    only_en = en_keys - zh_keys
    only_zh = zh_keys - en_keys
    if only_en:
        issues.append(
            f"[app.js] UI_TEXT: keys in en but missing in zh: {sorted(only_en)[:15]}{'...' if len(only_en) > 15 else ''}"
        )
    if only_zh:
        issues.append(
            f"[app.js] UI_TEXT: keys in zh but missing in en: {sorted(only_zh)[:15]}{'...' if len(only_zh) > 15 else ''}"
        )

    return issues


def check_app_js_bilingual_objects() -> list[str]:
    """Check app.js: ENV_LABELS, FIELD_LABELS, METRIC_LABELS, etc. must have { en, zh } per entry."""
    issues = []
    content = (DOCS_WEB / "app.js").read_text(encoding="utf-8")

    # VIEW_META and SECTION_MAP have nested structure: key: { label: {en,zh}, hint: {en,zh} }
    for name in ["ENV_LABELS", "FIELD_LABELS", "METRIC_LABELS"]:
        block = _extract_js_var_block(content, name)
        if not block:
            continue
        # Each entry: key: { en: "x", zh: "y" }
        for entry in re.finditer(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*\{([^}]+)\}", block):
            sub = entry.group(2)
            has_en = re.search(r"\ben\s*:", sub)
            has_zh = re.search(r"\bzh\s*:", sub)
            if not has_en or not has_zh:
                issues.append(f"[app.js] {name}.{entry.group(1)}: missing en or zh")

    # VIEW_META: each value has label: {en,zh}, hint: {en,zh}
    block = _extract_js_var_block(content, "VIEW_META")
    if block:
        for entry in re.finditer(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*\{", block):
            name = entry.group(1)
            rest = block[entry.end() : entry.end() + 300]
            for key in ["label", "hint"]:
                lm = re.search(rf"{key}\s*:\s*\{{([^}}]+)\}}", rest)
                if lm and ("en" not in lm.group(1) or "zh" not in lm.group(1)):
                    issues.append(f"[app.js] VIEW_META.{name}.{key}: missing en or zh")
                    break

    # SECTION_MAP: nested arrays of { label: {en,zh}, hint: {en,zh} }
    block = _extract_js_var_block(content, "SECTION_MAP")
    if block:
        for m in re.finditer(r"(?:label|hint)\s*:\s*\{([^}]+)\}", block):
            sub = m.group(1)
            if "en" not in sub or "zh" not in sub:
                issues.append("[app.js] SECTION_MAP section label/hint: missing en or zh")
                break
    return issues


def _extract_array_content(notes_block: str, key: str) -> str | None:
    """Extract content between [ and matching ] for key: [...]."""
    m = re.search(rf"\b{re.escape(key)}\s*:\s*\[", notes_block)
    if not m:
        return None
    start = m.end()
    depth = 1
    i = start
    in_str = False
    q = None
    while i < len(notes_block) and depth > 0:
        c = notes_block[i]
        if not in_str:
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
            elif c in "\"'":
                in_str = True
                q = c
        else:
            if c == "\\":
                i += 1
            elif c == q:
                in_str = False
        i += 1
    return notes_block[start : i - 1] if depth == 0 else None


def _count_array_string_elements(block: str) -> int:
    """Count string elements in a JS array [ "a", "b", "c" ]. Handles commas in strings."""
    if not block or block.strip() == "":
        return 0
    count = 0
    i = 0
    in_str = False
    q = None
    while i < len(block):
        c = block[i]
        if not in_str:
            if c in "\"'":
                in_str = True
                q = c
                count += 1
        else:
            if c == "\\":
                i += 1
            elif c == q:
                in_str = False
        i += 1
    return count


def _extract_js_var_block(content: str, var_name: str) -> str | None:
    """Extract first-level {...} block of const VAR = {...}."""
    pattern = rf"const\s+{re.escape(var_name)}\s*=\s*\{{"
    m = re.search(pattern, content)
    if not m:
        return None
    start = m.end()
    depth = 1
    i = start
    in_str = False
    q = None
    while i < len(content) and depth > 0:
        c = content[i]
        if not in_str:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c in "\"'":
                in_str = True
                q = c
        else:
            if c == "\\":
                i += 1
            elif c == q:
                in_str = False
        i += 1
    return content[start : i - 1]


def check_explorer_formulas() -> list[str]:
    """Check EXPLORER_FORMULAS: each env's notes.en and notes.zh arrays should have same length."""
    issues = []
    content = (DOCS_WEB / "app.js").read_text(encoding="utf-8")

    block = _extract_js_var_block(content, "EXPLORER_FORMULAS")
    if not block:
        return issues

    # Find each env: mab: { equation, notes: { en: [...], zh: [...] } }
    pos = 0
    while True:
        env_m = re.search(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*\{", block[pos:])
        if not env_m:
            break
        env_name = env_m.group(1)
        inner_start = pos + env_m.end()
        depth = 1
        i = inner_start
        in_str = False
        q = None
        while i < len(block) and depth > 0:
            c = block[i]
            if not in_str:
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                elif c in "\"'":
                    in_str = True
                    q = c
            else:
                if c == "\\":
                    i += 1
                elif c == q:
                    in_str = False
            i += 1
        env_block = block[inner_start : i - 1]
        pos = pos + env_m.end() + len(env_block) + 1

        notes_block = _extract_block_after_key(env_block, "notes")
        if not notes_block:
            continue
        en_arr_block = _extract_array_content(notes_block, "en")
        zh_arr_block = _extract_array_content(notes_block, "zh")
        if en_arr_block and zh_arr_block:
            en_len = _count_array_string_elements(en_arr_block)
            zh_len = _count_array_string_elements(zh_arr_block)
            if en_len != zh_len:
                issues.append(
                    f"[app.js] EXPLORER_FORMULAS.{env_name}.notes: en has {en_len} items, zh has {zh_len}"
                )
    return issues


def check_web_dashboard_py() -> list[str]:
    """Check web_dashboard.py: each _t(en, zh) call has both arguments."""
    issues = []
    path = PROJECT_ROOT / "evaluation" / "web_dashboard.py"
    content = path.read_text(encoding="utf-8")

    # _t("...", "...") or _t("...", "...\n...")
    for m in re.finditer(r"_t\s*\(\s*([^,)]+)\s*,\s*([^)]+)\)", content):
        en_arg = m.group(1).strip()
        zh_arg = m.group(2).strip()
        if not en_arg or en_arg in ('""', "''"):
            issues.append(
                f"[web_dashboard.py] _t() with empty en at ~line {content[: m.start()].count(chr(10)) + 1}"
            )
        if not zh_arg or zh_arg in ('""', "''"):
            issues.append(
                f"[web_dashboard.py] _t() with empty zh at ~line {content[: m.start()].count(chr(10)) + 1}"
            )

    return issues


def check_app_doc_sections() -> list[str]:
    """Check app.js: DOC_SECTIONS - en/zh key count should match (each bilingual pair has both)."""
    issues = []
    content = (DOCS_WEB / "app.js").read_text(encoding="utf-8")
    block = _extract_js_var_block(content, "DOC_SECTIONS")
    if not block:
        return issues
    en_count = len(re.findall(r"[,{\[]\s*en\s*:", block))
    zh_count = len(re.findall(r"[,{\[]\s*zh\s*:", block))
    if en_count != zh_count:
        issues.append(
            f"[app.js] DOC_SECTIONS: en appears {en_count} times, zh appears {zh_count} times (should match)"
        )
    return issues


def main() -> int:
    checks = [
        ("index.html (data-i18n pairs)", check_index_html),
        ("index.html (orphan text: stat-label, step-body p)", check_index_html_orphan_english),
        ("docs.js (T.en / T.zh)", check_docs_js),
        ("docs.js (NAV_SECTIONS)", check_docs_nav_sections),
        ("app.js (UI_TEXT)", check_app_js_ui_text),
        ("app.js (ENV_LABELS, etc.)", check_app_js_bilingual_objects),
        ("app.js (EXPLORER_FORMULAS.notes)", check_explorer_formulas),
        ("app.js (DOC_SECTIONS)", check_app_doc_sections),
        ("web_dashboard.py (_t)", check_web_dashboard_py),
    ]
    all_issues = []
    for name, fn in checks:
        try:
            issues = fn()
            for i in issues:
                all_issues.append(f"{name}: {i}")
        except Exception as e:
            all_issues.append(f"{name}: CHECK FAILED - {e}")

    if all_issues:
        print("i18n check FAILED. Issues found:\n")
        for line in all_issues:
            print(f"  - {line}")
        print(f"\nTotal: {len(all_issues)} issue(s)")
        return 1
    print("i18n check OK: every English string has a corresponding Chinese translation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
