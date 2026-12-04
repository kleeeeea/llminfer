"""通过 PYTHONPATH 自动加载的 PDB (pdb++) 定制化入口。

用法:
    PYTHONPATH="/Users/l/klee_code/by_function/llm_infer/pdb_hook:${PYTHONPATH}" python your_script.py

可选环境变量:
    PDBRC_PY            自定义 .pdbrc.py 路径 (默认 /Users/l/klee_code/shell_common/config/_data/.pdbrc.py)
    PDB_STRIP_PREFIXES  要裁掉的路径前缀, 冒号分隔 (默认 /Users/l/klee_code/)
"""

import importlib.util
import inspect
import os
import sys
import types

_DEFAULT_PDBRC_PY = "/Users/l/klee_code/shell_common/config/_data/.pdbrc.py"
_DEFAULT_STRIP_PREFIXES = ("/Users/l/klee_code/",)


def _get_strip_prefixes() -> tuple[str, ...]:
    raw = os.environ.get("PDB_STRIP_PREFIXES", "")
    if raw:
        prefixes = [p if p.endswith("/") else p + "/" for p in raw.split(":") if p]
    else:
        prefixes = list(_DEFAULT_STRIP_PREFIXES)
    return tuple(prefixes)


def _strip_path_prefix(filename: str) -> str:
    for prefix in _get_strip_prefixes():
        if filename.startswith(prefix):
            return filename[len(prefix) :]
    return filename


def _load_user_config_cls(pdb_mod, pdbrc_py: str):
    if not pdbrc_py or not os.path.isfile(pdbrc_py):
        return pdb_mod.DefaultConfig

    # 兼容 .pdbrc.py 中的 `from python_common.borrowed_klee_python_code.pdb import DefaultConfig`
    for pkg_name in ("python_common", "python_common.borrowed_klee_python_code"):
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = []
            sys.modules[pkg_name] = pkg
    sys.modules.setdefault("python_common.borrowed_klee_python_code.pdb", pdb_mod)

    try:
        spec = importlib.util.spec_from_file_location("_user_pdbrc", pdbrc_py)
        if spec and spec.loader:
            user_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(user_mod)
            if hasattr(user_mod, "Config"):
                return user_mod.Config
    except Exception as exc:
        print(
            f"[sitecustomize] 警告: 加载 {pdbrc_py} 失败 ({exc}), 回退默认 pdb++ 配置",
            file=sys.stderr,
        )
    return pdb_mod.DefaultConfig


def _patch_format_stack_entry(pdb_mod):
    """参考 python_common/common/borrowed_klee_python_code/pdb.py:501-520 & 1040-1049:
    裁掉仓库根路径前缀并输出与左侧完全一致的格式:
        current > [0] >
         by_function/llm_infer/.../xxx.py:123
        ClassName.func()
    方便在 PyCharm 终端中直接点击跳转。
    """
    PdbCls = pdb_mod.Pdb
    Color = getattr(pdb_mod, "Color", None)

    default_line_prefix = getattr(pdb_mod, "line_prefix", "\n-> ")

    def _custom_get_formatted_stack_entry(
        self, frame_lineno, prompt_prefix=default_line_prefix, frame_index=None
    ):
        frame, _lineno = frame_lineno
        if frame_index is None:
            frame_index = self.curindex
            lprefix = prompt_prefix
        else:
            frame_prefix_width = len(str(len(self.stack)))
            lprefix = "\n     " + (" " * frame_prefix_width)

        if frame is self.curframe:
            cur_tag = (
                Color.set(Color.red, "current > ")
                if (self.config.highlight and Color is not None and hasattr(Color, "red"))
                else "current > "
            )
            header = f"{cur_tag}[{frame_index}] >\n "
        else:
            header = f"[{frame_index}]  \n "

        return header + self.format_stack_entry(frame_lineno, lprefix)

    def _custom_format_stack_entry(self, frame_lineno, lprefix=": "):
        entry = super(PdbCls, self).format_stack_entry(frame_lineno, lprefix)
        entry = self.try_to_decode(entry)
        match = self.stack_entry_regexp.match(entry)
        if match:
            filename, lineno, other = match.groups()
            filename = _strip_path_prefix(filename)
            frame = frame_lineno[0]
            cls_prefix = ""
            if "self" in frame.f_locals:
                cls_prefix = f"{frame.f_locals['self'].__class__.__name__}."
            if self.config.highlight and Color is not None:
                filename = Color.set(self.config.filename_color, filename)
                lineno = Color.set(self.config.line_number_color, lineno)
            entry = f"{filename}:{lineno}\n{cls_prefix}{other}"
        if self.config.use_pygments is not False:
            loc, sep, source = entry.rpartition(lprefix)
            if sep:
                entry = loc + sep + self.format_source(source).rstrip()
        return entry

    if hasattr(PdbCls, "_get_formatted_stack_entry"):
        PdbCls._get_formatted_stack_entry = _custom_get_formatted_stack_entry
    PdbCls.format_stack_entry = _custom_format_stack_entry


def _customize_pdb():
    import pdb

    if not hasattr(pdb, "DefaultConfig"):
        return
    if getattr(pdb.Pdb, "_sitecustomize_pdb_patched", False):
        return

    pdbrc_py = os.environ.get("PDBRC_PY", _DEFAULT_PDBRC_PY)
    base_cfg = _load_user_config_cls(pdb, pdbrc_py)

    class _CustomPdbConfig(base_cfg):
        use_pygments = True
        highlight = True

    orig_init = pdb.Pdb.__init__
    if "Config" in inspect.signature(orig_init).parameters:
        def _patched_init(self, *args, **kwargs):
            kwargs.setdefault("Config", _CustomPdbConfig)
            return orig_init(self, *args, **kwargs)

        pdb.Pdb.__init__ = _patched_init

    _patch_format_stack_entry(pdb)
    pdb.Pdb._sitecustomize_pdb_patched = True


_customize_pdb()
