"""Deterministic 500-question Medical Anatomy Laboratory Quiz Bank.

Generates 500 distinct, medically accurate questions covering all 97 internal
anatomical structures across 10 systems and 6 clinical/physiological domains:
1. Primary Physiological Function
2. Detailed Mechanism (Step-by-step bodily role)
3. Clinical Pathology & Correlation
4. Blood Supply & Innervation
5. Anatomical Location & Neighboring Relations
6. Micro-Anatomy, Metrics & Latin Terminology
"""

from __future__ import annotations

import random
from typing import Any

from data.anatomy_db import STRUCTURES, SYSTEMS


def _build_500_questions() -> list[dict[str, Any]]:
    rng = random.Random(20261128)
    pool = [s for s in STRUCTURES.values() if s["id"] != "body_shell"]
    by_sys: dict[str, list[dict[str, Any]]] = {}
    for s in pool:
        by_sys.setdefault(s["systemId"], []).append(s)

    def make_options(target: dict[str, Any]) -> list[dict[str, str]]:
        same_sys = [x for x in by_sys.get(target["systemId"], []) if x["id"] != target["id"]]
        others = [x for x in pool if x["id"] != target["id"] and x["systemId"] != target["systemId"]]
        distractors = []
        if len(same_sys) >= 2:
            distractors.extend(rng.sample(same_sys, 2))
            distractors.extend(rng.sample(others, 1))
        else:
            distractors.extend(same_sys)
            distractors.extend(rng.sample(others, 3 - len(distractors)))
        opts = [{"id": target["id"], "name": target["name"]}] + [
            {"id": d["id"], "name": d["name"]} for d in distractors
        ]
        rng.shuffle(opts)
        return opts

    raw_items: list[dict[str, Any]] = []

    # 1. Curated high-yield clinical & physiological board-style vignettes (50+)
    curated = [
        ("skull", "Clinical", "A fracture at the pterion threatens laceration of the middle meningeal artery, causing an epidural hematoma beneath which structure?"),
        ("mandible", "Clinical", "Which facial bone is the only freely mobile bone of the skull and articulates at the temporomandibular joint (TMJ)?"),
        ("spine", "Clinical", "An L4-L5 intervertebral disc herniation occurs within which segmented axial structure?"),
        ("rib_cage", "Clinical", "During thoracentesis, needles are inserted along the superior border of which curved bones to avoid the subcostal neurovascular bundle?"),
        ("sternum", "Anatomy", "The sternal angle (of Louis) at T4-T5—marking the 2nd costal cartilage and tracheal carina—is a landmark on which midline bone?"),
        ("clavicle", "Clinical", "Which S-shaped bone is the most frequently fractured bone in the human body and struts the shoulder laterally?"),
        ("scapula", "Clinical", "Injury to the long thoracic nerve paralyzes serratus anterior, causing medial 'winging' of which flat triangular bone?"),
        ("humerus", "Clinical", "A midshaft fracture along the spiral groove threatens the radial nerve ('wrist drop') on which upper-arm bone?"),
        ("radius", "Clinical", "Falling onto an outstretched hand causes a dorsal Colles' fracture of which lateral forearm bone?"),
        ("femur", "Clinical", "An intracapsular neck fracture risking avascular necrosis of the femoral head affects which strongest bone in the body?"),
        ("patella", "Physiology", "Which largest sesamoid bone boosts quadriceps mechanical leverage at the knee by ~30%?"),
        ("fibula", "Clinical", "Trauma at the lateral neck of which slender lower-leg bone compresses the common fibular nerve and causes foot drop?"),
        ("sternocleidomastoid", "Clinical", "Which prominent neck muscle divides the cervical triangles and serves as a landmark for internal jugular central line placement?"),
        ("serratus_anterior", "Physiology", "Which saw-toothed lateral chest muscle protracts the scapula ('boxer's muscle') and keeps it flush against the rib cage?"),
        ("deltoids", "Clinical", "Intramuscular deltoid injections risk injuring the axillary nerve beneath which three-headed shoulder muscle?"),
        ("biceps", "Physiology", "Which two-headed arm muscle is the most powerful supinator of a flexed forearm as well as an elbow flexor?"),
        ("brachialis", "Physiology", "Which deep anterior arm muscle acts as the purest mechanical elbow flexor regardless of forearm rotation?"),
        ("erector_spinae", "Physiology", "Which three-column paraspinal muscle group maintains upright bipedal spinal posture against gravity?"),
        ("gluteus_maximus", "Clinical", "Deep intramuscular injections target the upper-outer quadrant of which heaviest human muscle to avoid the sciatic nerve?"),
        ("sartorius", "Anatomy", "Which longest strap muscle in the human body crosses obliquely over the thigh to permit cross-legged sitting?"),
        ("tibialis_anterior", "Clinical", "Weakness of which anterior lower-leg muscle leads to slap-foot gait and inability to clear toes during swing phase?"),
        ("soleus_achilles", "Physiology", "Which deep calf complex pumps venous blood uphill like a 'peripheral heart' and stores ~35% elastic stride energy?"),
        ("brain", "Clinical", "Occlusion of the middle cerebral artery impairs contralateral arm/face movement and speech centers in which organ?"),
        ("cerebellum", "Clinical", "Lesions of which posterior-fossa structure produce ipsilateral ataxia, intention tremor, and loss of balance coordination?"),
        ("brainstem", "Physiology", "Which skull-base neural stalk houses the automatic respiratory rhythm and vasomotor blood-pressure centers?"),
        ("cranial_nerves", "Physiology", "Which group of 12 paired nerves includes CN II (vision), CN V (facial touch), and CN X (vagus visceral tone)?"),
        ("spinal_cord", "Clinical", "Lumbar punctures are safely performed at L3-L4 below the conus medullaris termination of which CNS structure?"),
        ("brachial_plexus", "Clinical", "Traction on the C5-C6 upper trunk producing Erb's palsy ('waiter's tip') affects which neural switchboard?"),
        ("radial_ulnar_median", "Clinical", "Carpal Tunnel Syndrome results from compression of the median nerve within which upper-limb nerve group?"),
        ("sciatic_nerve", "Clinical", "Piriformis tightness or L5-S1 disc prolapse triggers radiating leg pain along which widest nerve in the body?"),
        ("heart", "Physiology", "Which four-chambered muscular pump circulates ~5 liters/min using SA/AV nodal conduction and one-way valves?"),
        ("coronary_arteries", "Clinical", "Blockage of the left anterior descending (LAD) branch deprives left ventricular myocardium of oxygen in which vessel group?"),
        ("aorta", "Clinical", "Tear of the tunica intima in which largest elastic artery produces an aortic dissection?"),
        ("carotid_circle_willis", "Clinical", "Berry aneurysms that rupture into subarachnoid space typically arise at junctions of which cerebral arterial ring?"),
        ("pulmonary_circulation", "Physiology", "In which vascular circuit do arteries carry deoxygenated blood while veins return oxygenated blood to the left atrium?"),
        ("larynx", "Clinical", "Emergency cricothyrotomy accesses the airway between thyroid and cricoid cartilages in which vocal organ?"),
        ("trachea", "Anatomy", "Which 10-12 cm airway tube is propped open by 16-20 C-shaped hyaline cartilage rings down to the carina?"),
        ("diaphragm", "Physiology", "Innervated by C3-C5 phrenic nerves, which dome-shaped partition generates ~75% of quiet inspiratory volume?"),
        ("stomach", "Physiology", "Which J-shaped organ secretes HCl (pH ~1.5-2), pepsinogen, and Intrinsic Factor for vitamin B12 absorption?"),
        ("liver", "Physiology", "Which 1.5 kg dual-blood-supply gland synthesizes albumin/clotting factors, detoxifies ammonia to urea, and produces bile?"),
        ("gallbladder", "Clinical", "Cholesterol stones blocking the cystic duct trigger painful biliary colic in which bile-concentrating sac?"),
        ("duodenum", "Anatomy", "Which C-shaped first segment of the small intestine wraps the pancreatic head and receives bile and pancreatic juice?"),
        ("small_intestine", "Physiology", "Which ~6-meter coiled organ absorbs ~90% of nutrients via villi, microvilli, and lymphatic lacteals?"),
        ("appendix", "Clinical", "Obstruction by a fecalith shifts periumbilical pain to McBurney's point in which lymphoid cecal pouch?"),
        ("kidneys", "Physiology", "Which retroperitoneal organs filter ~180 L of plasma daily via ~2 million total nephrons and secrete renin & EPO?"),
        ("urinary_bladder", "Physiology", "Lined by stretch-tolerant transitional urothelium and detrusor muscle, which pelvic organ stores ~500 mL of urine?"),
        ("prostate_gland", "Clinical", "Age-related transitional-zone enlargement (BPH) narrows the proximal urethra inside which walnut-sized male gland?"),
        ("ovaries_tubes", "Clinical", "Ectopic pregnancy most commonly implants inside the ampullary region of which female reproductive structure?"),
        ("pituitary_gland", "Clinical", "A tumor expanding superiorly out of the sella turcica compresses the optic chiasm above which master endocrine gland?"),
        ("thyroid_gland", "Physiology", "Which butterfly-shaped anterior neck gland traps iodine to synthesize T3 and T4 metabolic hormones?"),
        ("parathyroid_glands", "Clinical", "Accidental removal during thyroid surgery causes acute hypocalcemic tetany due to loss of which 4 tiny glands?"),
        ("adrenal_glands", "Physiology", "Which suprarenal organs secrete aldosterone, cortisol, and fight-or-flight epinephrine/norepinephrine?"),
        ("endocrine_pancreas", "Clinical", "Autoimmune destruction of insulin-secreting beta cells causes Type 1 diabetes within which microscopic clusters?"),
        ("eyes_optic", "Clinical", "Elevated intraocular pressure damages retinal ganglion axons at the optic disc in which special sensory organ?"),
        ("inner_ear", "Clinical", "Dislodged otolith crystals inside semicircular canals cause spinning vertigo (BPPV) within which temporal-bone organ?"),
        ("thymus", "Physiology", "Which anterior mediastinal organ behind the manubrium trains immature bone-marrow lymphocytes into mature T-cells?"),
        ("spleen", "Clinical", "Blunt left lower rib trauma most frequently lacerates which blood-filtering lymphoid organ?"),
        ("lymph_nodes_ducts", "Physiology", "Which system reclaims ~3 L/day of interstitial fluid and transports dietary fats via the thoracic duct?"),
    ]

    for tid, cat, prompt in curated:
        t = STRUCTURES[tid]
        raw_items.append(
            {
                "targetId": tid,
                "systemId": t["systemId"],
                "category": cat,
                "difficulty": "Clinical" if cat == "Clinical" else "Foundational",
                "prompt": prompt,
                "hint": f"System: {t['systemId'].replace('_', ' ').title()} · Region: {t['region']}",
                "options": make_options(t),
                "explanation": f"{t['name']} ({t['latinName']}) — {t['clinicalNote']}",
            }
        )

    # 2. Systematic multi-angle question expansion across all 97 structures until we reach 500
    templates = [
        ("Primary Function", "Foundational", lambda s: f"Which anatomical structure's primary role is: {s['function']}"),
        ("Location & Relations", "Foundational", lambda s: f"Situated in the {s['region']} ({s['location']}), which structure lies {s['relations'][0].lower() + s['relations'][1:] if s['relations'] else s['location']}?"),
        ("Vascular & Neural", "Advanced", lambda s: f"Which structure receives blood via [{s['bloodSupply']}] and neural supply via [{s['innervation']}]?"),
        ("Clinical Correlation", "Clinical", lambda s: f"Clinical Lab Case: {s['clinicalNote']} — Identify the involved structure."),
        ("Micro-Anatomy & Metrics", "Advanced", lambda s: f"Histology & Metrics ({s['metrics']}): {s['microAnatomy']}. Which structure matches this profile?"),
        ("Latin & Morphology", "Foundational", lambda s: f"Known anatomically as '{s['latinName']}', identify the structure described as: {s['description']}"),
    ]

    # Add up to 2 detailedFunction questions per structure (~194 items) so all
    # template categories (including Advanced Vascular/Micro-Anatomy) also appear
    for s in pool:
        dfs = list(s.get("detailedFunctions", []))
        rng.shuffle(dfs)
        for df_idx, df in enumerate(dfs[:2]):
            if len(raw_items) >= 260:
                break
            diff_cycle = ("Foundational", "Clinical", "Advanced")
            raw_items.append(
                {
                    "targetId": s["id"],
                    "systemId": s["systemId"],
                    "category": "Detailed Function",
                    "difficulty": diff_cycle[df_idx % len(diff_cycle)],
                    "prompt": f"Physiological Mechanism: Which body structure performs this function — \"{df}\"",
                    "hint": f"Region: {s['region']} · Metrics: {s['metrics']}",
                    "options": make_options(s),
                    "explanation": f"{s['name']}: {df}",
                }
            )
        if len(raw_items) >= 260:
            break

    # Fill remaining slots cleanly across all templates & structures up to exactly 500
    t_idx = 0
    while len(raw_items) < 500:
        cat_name, diff, fn = templates[t_idx % len(templates)]
        shuffled = list(pool)
        rng.shuffle(shuffled)
        for s in shuffled:
            if len(raw_items) >= 500:
                break
            raw_items.append(
                {
                    "targetId": s["id"],
                    "systemId": s["systemId"],
                    "category": cat_name,
                    "difficulty": diff,
                    "prompt": fn(s),
                    "hint": f"Region: {s['region']} · Latin: {s['latinName']}",
                    "options": make_options(s),
                    "explanation": f"{s['name']} ({s['latinName']}): {s['function']}",
                }
            )
        t_idx += 1

    # Number questions 1..500 deterministically after shuffling for variety
    rng.shuffle(raw_items)
    for idx, q in enumerate(raw_items[:500], start=1):
        q["number"] = idx
    return raw_items[:500]


QUIZ_BANK: list[dict[str, Any]] = _build_500_questions()


def query_quiz(
    count: int = 10,
    system_id: str = "all",
    difficulty: str = "all",
    offset: int = 0,
    mode: str = "random",
) -> dict[str, Any]:
    """Return filtered quiz questions from the 500-question medical bank."""
    filtered = QUIZ_BANK
    if system_id and system_id != "all":
        filtered = [q for q in filtered if q["systemId"] == system_id]
    if difficulty and difficulty != "all":
        filtered = [q for q in filtered if q["difficulty"].lower() == difficulty.lower()]

    if mode == "sequential":
        slice_q = filtered[offset : offset + count]
    else:
        k = min(count, len(filtered))
        slice_q = random.sample(filtered, k=k) if k > 0 else []

    return {
        "totalBankSize": len(QUIZ_BANK),
        "matchedCount": len(filtered),
        "questions": slice_q,
    }
