"""Automated verification tests for GLB integrity, 98 structures, and 500-question quiz bank."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from data.anatomy_db import STRUCTURES, SYSTEMS
from data.quiz_bank import QUIZ_BANK, query_quiz

MODELS_DIR = Path(__file__).resolve().parent.parent / "assets" / "models"


def parse_glb_node_names(path: Path) -> list[str]:
    raw = path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67, f"{path.name}: invalid glTF magic"
    assert version == 2, f"{path.name}: expected glTF version 2"
    assert total_len == len(raw), f"{path.name}: total length mismatch"

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    assert json_type == 0x4E4F534A, f"{path.name}: missing JSON chunk"
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    # Verify TEXCOORD_0 present on primitives
    for m in gltf.get("meshes", []):
        for prim in m.get("primitives", []):
            assert "TEXCOORD_0" in prim["attributes"]
    return [n["name"] for n in gltf.get("nodes", [])]


def test_all_10_systems_and_98_structures_in_glb():
    assert len(SYSTEMS) == 10
    assert len(STRUCTURES) == 98
    assert (MODELS_DIR / "body_shell.glb").exists()
    assert "body_shell" in parse_glb_node_names(MODELS_DIR / "body_shell.glb")

    for sys in SYSTEMS:
        glb_path = MODELS_DIR / f"{sys['id']}.glb"
        assert glb_path.exists(), f"Missing GLB for {sys['id']}"
        node_names = set(parse_glb_node_names(glb_path))
        for struct_id in sys["structures"]:
            assert struct_id in STRUCTURES, f"Missing DB entry for {struct_id}"
            assert struct_id in node_names, f"Missing 3D mesh node {struct_id} in {glb_path.name}"


def test_500_lab_quiz_bank():
    assert len(QUIZ_BANK) == 500
    for q in QUIZ_BANK:
        assert q["targetId"] in STRUCTURES
        assert len(q["options"]) == 4
        assert any(o["id"] == q["targetId"] for o in q["options"])

    full = query_quiz(count=500, mode="sequential", offset=0)
    assert full["totalBankSize"] == 500
    assert len(full["questions"]) == 500

    nerv = query_quiz(count=25, system_id="nervous")
    assert len(nerv["questions"]) > 0
    assert all(q["systemId"] == "nervous" for q in nerv["questions"])

    for sys in SYSTEMS:
        res = query_quiz(count=20, system_id=sys["id"])
        assert res["matchedCount"] > 0, f"No questions for system {sys['id']}"

    for diff in ("Foundational", "Clinical", "Advanced"):
        res = query_quiz(count=20, difficulty=diff)
        assert res["matchedCount"] > 0, f"No questions for difficulty {diff}"
