"""Unit tests for PackageResources and ProductModules (Python 3.10-3.14+)."""

import hashlib
import importlib
from pathlib import Path
import shutil
import sys
import warnings

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import compilerinfra.modules as modules_mod
from compilerinfra.modules import PackageResources, ProductModules
from compilerinfra.tree import SDK_VERSION, tree, write


def _write_assets(assets_root: Path, files: dict[str, bytes]) -> list[dict]:
    manifest = []
    for rel_path, content in sorted(files.items()):
        dest = assets_root / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        if rel_path.startswith("frontend/"):
            manifest.append(
                {
                    "path": rel_path,
                    "kind": "frontend",
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
        elif rel_path.startswith("runtime/"):
            unit = "/".join(rel_path.split("/")[:2])
            manifest.append(
                {
                    "path": rel_path,
                    "kind": "runtime",
                    "unit": unit,
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
    return manifest


def test_modules_import_without_py314_deprecations():
    if sys.version_info >= (3, 11):
        from importlib.resources.abc import ResourceReader as ExpectedReader

        assert issubclass(PackageResources, ExpectedReader)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        importlib.reload(modules_mod)


def test_package_resources_contract():
    directory = Path("frontend/mypkg")
    files = {
        directory: b"ignored-dir-placeholder",
        Path("frontend/mypkg/lut.bin"): b"\x01\x02\x03\x04",
        Path("frontend/mypkg/schema.json"): b'{"rank": 2}',
        Path("frontend/mypkg/sub/nested.txt"): b"nested-payload",
        Path("frontend/other/unrelated.txt"): b"other-package",
    }
    reader = PackageResources(files, directory)

    stream_a = reader.open_resource("lut.bin")
    stream_b = reader.open_resource("lut.bin")
    assert stream_a is not stream_b
    assert stream_a.read() == b"\x01\x02\x03\x04"
    assert reader.open_resource("schema.json").read() == b'{"rank": 2}'

    with pytest.raises(FileNotFoundError):
        reader.open_resource("missing.bin")
    with pytest.raises(FileNotFoundError):
        reader.open_resource("sub")
    with pytest.raises(FileNotFoundError):
        reader.resource_path("lut.bin")
    with pytest.raises(FileNotFoundError):
        reader.resource_path("missing.bin")

    assert reader.is_resource("lut.bin") is True
    assert reader.is_resource("schema.json") is True
    assert reader.is_resource("sub") is False
    assert reader.is_resource("missing.bin") is False

    assert reader.contents() == {"lut.bin", "schema.json", "sub"}


def test_product_modules_frontend_loading_and_resources(tmp_path: Path):
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir(parents=True)
    library = lib_dir / "libdemo.so"
    library.write_bytes(b"")
    assets_root = lib_dir / "demo.assets"

    asset_files = {
        "frontend/python/importer.py": (
            b"import importlib.resources\n"
            b"import importlib.util\n"
            b"import sys\n"
            b"import pkg\n"
            b"from pkg import helper\n\n"
            b"def root_ir(payload: bytes) -> bytes:\n"
            b"    assert importlib.util.find_spec('pkg.helper') is not None\n"
            # Python 3.10 uses open_resource through its legacy public API.
            b"    if sys.version_info < (3, 11):\n"
            b"        table = importlib.resources.read_binary(pkg, 'table.json')\n"
            b"    else:\n"
            b"        table = importlib.resources.files(pkg).joinpath('table.json').read_bytes()\n"
            b"    return payload + b':' + helper.TAG + b':' + table\n"
        ),
        "frontend/python/pkg/__init__.py": b"PACKAGE_READY = True\n",
        "frontend/python/pkg/helper.py": (
            b"from . import PACKAGE_READY\n"
            b"assert PACKAGE_READY is True\n"
            b"TAG = b'ok'\n"
        ),
        "frontend/python/pkg/table.json": b'{"v":1}',
    }
    description = {
        "product": {
            "name": "demo",
            "frontend": {"language": "python", "entry": "importer:root_ir"},
        },
        "runtimes": {},
        "units": {},
        "assets": _write_assets(assets_root, asset_files),
    }

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        loader = ProductModules(library, description)
    try:
        assert loader in sys.meta_path
        out = loader(b"input")
        assert out == b'input:ok:{"v":1}'

        pkg_reader = loader.get_resource_reader(f"{loader.namespace}.frontend.pkg")
        assert pkg_reader.is_resource("table.json") is True
        assert pkg_reader.open_resource("table.json").read() == b'{"v":1}'
        assert "table.json" in pkg_reader.contents()
        with pytest.raises(FileNotFoundError):
            pkg_reader.resource_path("table.json")
    finally:
        ns = loader.namespace
        loader.close()

    assert loader not in sys.meta_path
    assert not [k for k in sys.modules if k == ns or k.startswith(ns + ".")]


def test_product_modules_manifest_path_and_return_type(tmp_path: Path):
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir(parents=True)
    library = lib_dir / "libdemo.so"
    library.write_bytes(b"")
    assets_root = lib_dir / "demo.assets"

    # 1. Non-bytes return from frontend entry must raise TypeError.
    bad_return_assets = _write_assets(
        assets_root,
        {"frontend/python/importer.py": b"def root_ir(x):\n    return 'not-bytes'\n"},
    )
    desc = {
        "product": {
            "name": "demo",
            "frontend": {"language": "python", "entry": "importer:root_ir"},
        },
        "runtimes": {},
        "units": {},
        "assets": bad_return_assets,
    }
    loader = ProductModules(library, desc)
    try:
        with pytest.raises(TypeError, match="must return bytes"):
            loader(b"x")
    finally:
        loader.close()

    # The installed manifest accepts paths relative to the assets directory.
    bad_return_assets[0]["path"] = "frontend/python/../outside.py"
    with pytest.raises(ValueError, match="escapes installation"):
        ProductModules(library, desc)


def test_product_modules_ancestor_runtime_isolation(tmp_path: Path):
    """Verify runtime/<owner> can import itself and declared ancestors, never descendants, siblings, or frontend."""
    product_root = tmp_path / "product"
    product_root.mkdir()
    write(product_root / "cmake/default.json", {"nodes": {}, "exits": {}})
    write(
        product_root / "product.json",
        {
            "name": "isolated_demo",
            "version": "1.0.0",
            "compilerinfra": SDK_VERSION,
            "levels": [
                {"name": "algorithm", "responsibility": "Algorithmic tile ops"},
                {"name": "execution", "responsibility": "CPU execution schedule"},
            ],
            "nodes": [
                {
                    "name": "tile",
                    "level": "algorithm",
                    "parent": "entry",
                    "contract": "Tile IR",
                    "boundaries": ["canonical"],
                },
                {
                    "name": "cpu",
                    "level": "execution",
                    "parent": "tile@canonical",
                    "contract": "CPU IR",
                    "boundaries": ["tasked"],
                },
            ],
            "exits": [
                {
                    "name": "weft",
                    "at": "cpu@tasked",
                    "description": "Weft exit",
                    "boundaries": ["callable"],
                },
                {
                    "name": "ref",
                    "at": "cpu@tasked",
                    "description": "Reference sibling exit",
                    "boundaries": ["callable"],
                },
            ],
            "runtimes": ["tile", "cpu", "weft", "ref"],
            "frontend": {"language": "python", "entry": "importer:root_ir"},
            "configuration": "cmake/default.json",
            "build": {"configure_args": []},
            "install": {"python": sys.executable},
        },
    )

    unit_dirs = [
        "frontend/python",
        "levels/algorithm/tile",
        "levels/execution/cpu",
        "exits/weft",
        "exits/ref",
        "runtime/tile",
        "runtime/cpu",
        "runtime/weft",
        "runtime/ref",
    ]
    for udir in unit_dirs:
        p = product_root / udir
        p.mkdir(parents=True, exist_ok=True)
        (p / "CMakeLists.txt").write_text("compilerinfra_unit(SOURCES Stub.cpp)\n")

    source_files = {
        "frontend/python/importer.py": (
            b"FRONTEND_TAG = 'frontend_only'\n"
            b"def root_ir(v: bytes) -> bytes:\n"
            b"    return v\n"
        ),
        "runtime/tile/codec.py": (
            b"import builtins\n"
            b"import importlib\n\n"
            b"TILE_MAGIC = 42\n\n"
            b"def bad_import_descendant_cpu():\n"
            b"    import runtime.cpu.runner\n\n"
            b"def bad_import_descendant_weft_dynamic():\n"
            b"    return importlib.import_module('runtime.weft.launch')\n\n"
            b"def bad_import_via_builtins():\n"
            b"    return builtins.__import__('runtime.cpu.runner')\n\n"
            b"def bad_import_frontend():\n"
            b"    import frontend.importer\n\n"
            b"def bad_import_bare_frontend():\n"
            b"    import importer\n"
        ),
        "runtime/cpu/runner.py": (
            b"from runtime.tile import codec\n\n"
            b"CPU_VALUE = codec.TILE_MAGIC + 8\n\n"
            b"def bad_import_exit():\n"
            b"    from runtime.weft import launch\n"
        ),
        "runtime/weft/__init__.py": b"WEFT_PKG = 'weft'\n",
        "runtime/weft/launch.py": (
            b"import importlib\n"
            b"from . import WEFT_PKG\n"
            b"from runtime.tile import codec\n"
            b"import runtime.cpu.runner as cpu_runner\n\n"
            b"def summary():\n"
            b"    dyn_tile = importlib.import_module('runtime.tile.codec')\n"
            b"    return (WEFT_PKG, codec.TILE_MAGIC, cpu_runner.CPU_VALUE, dyn_tile.TILE_MAGIC)\n\n"
            b"def bad_import_sibling_exit():\n"
            b"    import runtime.ref.check\n"
        ),
        "runtime/ref/check.py": (
            b"from runtime.cpu import runner\n"
            b"REF_VALUE = runner.CPU_VALUE\n"
        ),
    }

    lib_dir = tmp_path / "install/lib"
    lib_dir.mkdir(parents=True)
    library = lib_dir / "libisolated_demo.so"
    library.write_bytes(b"")
    assets_root = lib_dir / "isolated_demo.assets"

    for rel_path, content in source_files.items():
        src = product_root / rel_path
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(content)

    model = tree(product_root)
    for asset in model["assets"]:
        src_path = Path(asset.pop("source"))
        dst = assets_root / asset["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst)

    loader = ProductModules(library, model)
    try:
        # Allowed self + ancestor runtime imports succeed.
        weft_launch = loader.runtime("weft", "launch")
        assert weft_launch.summary() == ("weft", 42, 50, 42)

        cpu_runner = loader.runtime("cpu", "runner")
        assert cpu_runner.CPU_VALUE == 50

        ref_check = loader.runtime("ref", "check")
        assert ref_check.REF_VALUE == 50

        # Forbidden descendant, sibling, and frontend imports raise ImportError.
        tile_codec = loader.runtime("tile", "codec")
        with pytest.raises(ImportError, match=r"runtime/tile cannot import runtime\.cpu"):
            tile_codec.bad_import_descendant_cpu()
        with pytest.raises(ImportError, match=r"runtime/tile cannot import runtime\.weft"):
            tile_codec.bad_import_descendant_weft_dynamic()
        with pytest.raises(ImportError, match=r"runtime/tile cannot import runtime\.cpu"):
            tile_codec.bad_import_via_builtins()
        with pytest.raises(ImportError, match=r"runtime/tile cannot import frontend"):
            tile_codec.bad_import_frontend()
        with pytest.raises(ImportError, match=r"runtime/tile cannot import frontend"):
            tile_codec.bad_import_bare_frontend()

        with pytest.raises(ImportError, match=r"runtime/cpu cannot import runtime\.weft"):
            cpu_runner.bad_import_exit()

        with pytest.raises(ImportError, match=r"runtime/weft cannot import runtime\.ref"):
            weft_launch.bad_import_sibling_exit()

        with pytest.raises(ValueError, match="unknown runtime unknown"):
            loader.runtime("unknown", "")
        with pytest.raises(ModuleNotFoundError):
            loader.runtime("tile", "nonexistent")
    finally:
        loader.close()


def test_fp64_mode_preserves_untruncated_intermediate_across_narrow_roundtrips():
    torch = pytest.importorskip("torch")
    from compilerinfra_bench.numerics import evaluate_outputs, run_dual_oracle

    def clone_tree(tree):
        return tuple(x.clone() for x in tree)

    g = torch.Generator().manual_seed(7)
    a = torch.randn(16, 64, generator=g, dtype=torch.bfloat16)
    b = torch.randn(16, 64, generator=g, dtype=torch.float32)
    c = torch.randn(64, 32, generator=g, dtype=torch.bfloat16)

    def narrow_intermediate_oracle(inputs):
        x, scale, w = inputs
        # Intermediate BF16/FP16 round-trips must not corrupt fp64_expected.
        scaled = (x.float() * scale).to(x.dtype).float()
        mixed = scaled.half().to(torch.float32)
        return mixed @ w.float()

    expected, fp64_expected = run_dual_oracle(narrow_intermediate_oracle, (a, b, c), clone_fn=clone_tree)
    exact_fp64 = (a.to(torch.float64) * b.to(torch.float64)) @ c.to(torch.float64)
    assert fp64_expected.dtype == torch.float64
    assert torch.allclose(fp64_expected, exact_fp64, rtol=1e-12, atol=1e-12)
    assert not torch.allclose(expected.to(torch.float64), exact_fp64, rtol=1e-4, atol=1e-4)

    # Full-FP32 fused execution (like TorchInductor) is closer to exact_fp64 than the BF16/FP16 reference and passes.
    fused_fp32 = (a.float() * b) @ c.float()
    verdict = evaluate_outputs(fused_fp32, expected, fp64_expected)
    assert verdict.passed, verdict.summary


class _FakeSpecCompiler:
    """Minimal Compiler double exercising AST capture and MLIR boundary verification."""

    def root_ir(self, source: bytes) -> bytes:
        import ast

        mod = ast.parse(source.decode("utf-8"))
        if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
            raise ValueError("expected one kernel definition")
        fn = mod.body[0]
        lines = ["module {"]
        for stmt in fn.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                op_name = getattr(call.func, "attr", getattr(call.func, "id", ""))
                if op_name == "unsupported_frontend":
                    raise ValueError(f"unsupported frontend construct {op_name}")
                lines.append(
                    f'  "kir.{op_name}"() : () -> () loc("{fn.name}":{stmt.lineno}:{stmt.col_offset + 1})'
                )
        lines.append("}")
        return ("\n".join(lines) + "\n").encode("utf-8")

    def compile(
        self,
        source: bytes,
        *,
        exit: str,
        through: str | None = None,
        text: bool = False,
        **_kwargs,
    ) -> bytes:
        from compilerinfra import CompilationError

        assert text is True
        ir_text = source.decode("utf-8")
        for idx, raw_line in enumerate(ir_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if '"kir.bad_boundary"' in stripped:
                loc_idx = stripped.find("loc(")
                loc_str = stripped[loc_idx:] if loc_idx != -1 else f'loc("-":{idx}:3)'
                raise CompilationError(
                    {
                        "compilation_id": "cid-spec-test",
                        "error": (
                            f"{exit}: invalid IR at output boundary '{through}'\n"
                            f"{loc_str}: operation 'kir.bad_boundary' violates {through} contract"
                        ),
                    }
                )
            if '"bad.mlir_op"' in stripped:
                raise CompilationError(
                    {
                        "compilation_id": "cid-mlir-test",
                        "error": f'loc("-":{idx}:5): unknown operation \'bad.mlir_op\' at {through}',
                    }
                )
        return source


def test_verify_markdown_spec_passes_and_filters_sections(tmp_path: Path):
    from compilerinfra import SpecVerificationError, verify_markdown_spec

    spec = tmp_path / "design.md"
    spec.write_text(
        "# Design Spec\n"
        "\n"
        "Prose introduction.\n"
        "\n"
        "## 五个作者程序\n"
        "\n"
        "### 1．Stable softmax\n"
        "\n"
        "```python\n"
        "import demo_dsl as I\n"
        "\n"
        "@I.kernel\n"
        "def softmax():\n"
        "    I.reduce_max()\n"
        "    I.normalize()\n"
        "```\n"
        "\n"
        "```python no-verify\n"
        "def draft_only():\n"
        "    I.bad_boundary()\n"
        "```\n"
        "\n"
        "## Unverified Appendix\n"
        "\n"
        "```python\n"
        "def broken_appendix():\n"
        "    I.bad_boundary()\n"
        "```\n",
        encoding="utf-8",
    )

    compiler = _FakeSpecCompiler()
    report = verify_markdown_spec(
        spec,
        compiler,
        exit_name="weft",
        through="kir@canonical",
        fence="python",
        section="五个作者程序",
    )
    assert report["verified_count"] == 1
    assert report["blocks"][0]["fence_line"] == 9
    assert report["blocks"][0]["start_line"] == 10
    assert report["blocks"][0]["end_line"] == 15

    with pytest.raises(SpecVerificationError) as exc_info:
        verify_markdown_spec(
            spec,
            compiler,
            exit_name="weft",
            through="kir@canonical",
            fence="python",
        )
    # Line 27 is `    I.bad_boundary()` inside `broken_appendix`.
    assert exc_info.value.line == 27
    assert str(exc_info.value).startswith(f"{spec.resolve()}:27:5:")
    assert "kir.bad_boundary" in str(exc_info.value)


def test_verify_markdown_spec_maps_syntax_frontend_and_mlir_lines(tmp_path: Path):
    from compilerinfra import SpecVerificationError, verify_markdown_spec

    compiler = _FakeSpecCompiler()

    bad_syntax = tmp_path / "bad_syntax.md"
    bad_syntax.write_text(
        "# Spec\n"
        "\n"
        "```python\n"
        "def ok_header():\n"
        "    x = (\n"
        "```\n",
        encoding="utf-8",
    )
    with pytest.raises(SpecVerificationError) as syn_exc:
        verify_markdown_spec(
            bad_syntax, compiler, exit_name="weft", through="kir@canonical"
        )
    assert syn_exc.value.line == 5
    assert "SyntaxError" in str(syn_exc.value)

    bad_frontend = tmp_path / "bad_frontend.md"
    bad_frontend.write_text(
        "# Spec\n"
        "Intro line 2\n"
        "Intro line 3\n"
        "```python\n"
        "import demo_dsl as I\n"
        "\n"
        "def ker():\n"
        "    I.reduce_max()\n"
        "    I.unsupported_frontend()\n"
        "```\n",
        encoding="utf-8",
    )
    with pytest.raises(SpecVerificationError) as fe_exc:
        verify_markdown_spec(
            bad_frontend, compiler, exit_name="weft", through="kir@canonical"
        )
    assert fe_exc.value.line == 9
    assert fe_exc.value.column == 5
    assert "unsupported_frontend" in str(fe_exc.value)

    bad_mlir = tmp_path / "bad_mlir.md"
    bad_mlir.write_text(
        "# IR Spec\n"
        "\n"
        "```mlir\n"
        "module {\n"
        '  "kir.ok"() : () -> ()\n'
        '  "bad.mlir_op"() : () -> ()\n'
        "}\n"
        "```\n",
        encoding="utf-8",
    )
    with pytest.raises(SpecVerificationError) as mlir_exc:
        verify_markdown_spec(
            bad_mlir,
            compiler,
            exit_name="weft",
            through="kir@canonical",
            fence="mlir",
        )
    assert mlir_exc.value.line == 6
    assert str(mlir_exc.value).startswith(f"{bad_mlir.resolve()}:6:5:")


def test_compilerinfra_dev_verify_spec_cli_and_catalog(tmp_path: Path, monkeypatch, capsys):
    agent_dir = str(Path(__file__).resolve().parents[1] / "agent")
    if agent_dir not in sys.path:
        sys.path.insert(0, agent_dir)
    import compilerinfra_agent
    from compilerinfra import verify_markdown_spec
    from compilerinfra_dev.actions import Catalog

    spec = tmp_path / "cli_spec.md"
    spec.write_text(
        "# CLI Spec\n"
        "\n"
        "```python\n"
        "def ok_kernel():\n"
        "    I.reduce_max()\n"
        "```\n",
        encoding="utf-8",
    )

    class _DummyScope:
        workspace = tmp_path
        profile = "development"
        values = {}
        base_key = "k0"

        def __init__(self, *_args, **_kwargs):
            pass

        def verify_spec(self, markdown_path, exit_name, through, *, id="base", fence="python", section=None):
            assert id == "base"
            return verify_markdown_spec(
                markdown_path,
                _FakeSpecCompiler(),
                exit_name=exit_name,
                through=through,
                fence=fence,
                section=section,
            )

        def close(self):
            pass

    monkeypatch.setattr(compilerinfra_agent, "Scope", _DummyScope)
    rc = compilerinfra_agent._run_verify_spec_cli(
        [str(spec), "--exit", "weft", "--through", "kir@canonical"]
    )
    assert rc == 0
    out_json = capsys.readouterr().out
    assert '"verified_count": 1' in out_json

    bad_spec = tmp_path / "cli_bad.md"
    bad_spec.write_text(
        "# Broken\n"
        "\n"
        "```python\n"
        "def bad():\n"
        "    I.bad_boundary()\n"
        "```\n",
        encoding="utf-8",
    )
    rc_bad = compilerinfra_agent._run_verify_spec_cli(
        [str(bad_spec), "--exit", "weft", "--through", "kir@canonical"]
    )
    assert rc_bad == 1
    err_text = capsys.readouterr().err
    assert f"{bad_spec.resolve()}:5:5:" in err_text

    cat = Catalog(_DummyScope())
    schemas = cat.schemas()
    assert "verify-spec" in schemas
    assert set(schemas["verify-spec"]["parameters"]["required"]) >= {
        "markdown_path",
        "exit_name",
        "through",
    }



