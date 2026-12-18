"""Index knowledge-base docs into pgvector/DB and evaluate hit@3 on 15 questions."""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db import Base, SessionLocal
from app.rag.retriever import index_knowledge_base, search_docs

EVAL_QUESTIONS = [
    ("What is the maximum order quantity cap for AI drafts?", "procurement_policy.md"),
    ("When should a REORDER recommendation be triggered?", "procurement_policy.md"),
    ("Should order quantities be rounded to MOQ?", "procurement_policy.md"),
    ("When should we switch to a backup supplier?", "supplier_sla_rules.md"),
    ("What is the minimum supplier reliability target?", "supplier_sla_rules.md"),
    ("What late delivery rate triggers SWITCH_SUPPLIER?", "supplier_sla_rules.md"),
    ("What is a supplier_outage anomaly and how do we respond?", "anomaly_playbook.md"),
    ("How is an over_order anomaly detected?", "anomaly_playbook.md"),
    ("What should we do during an over_order event?", "anomaly_playbook.md"),
    ("What is the max days of cover for perishable FOODS items?", "food_category_rules.md"),
    ("What service level target applies to FOODS SKUs?", "food_category_rules.md"),
    ("When are HOBBIES and HOUSEHOLD items flagged as OVERSTOCK?", "hobbies_household_rules.md"),
    ("Which categories have 59% to 66% zero-sales days?", "hobbies_household_rules.md"),
    ("Why are single-source SKUs high risk?", "emergency_expedite_policy.md"),
    ("When should a single-source SKU be marked HIGH severity?", "emergency_expedite_policy.md"),
]


def main() -> None:
    if SessionLocal is not None:
        db = SessionLocal()
    else:
        eng = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(eng)
        db = sessionmaker(bind=eng)()

    n_chunks = index_knowledge_base(db)
    hits = 0
    for q, expected in EVAL_QUESTIONS:
        res = search_docs(db, q, top_k=3)
        files = [r["source_file"] for r in res]
        ok = expected in files
        hits += int(ok)
        print(f"[{'HIT' if ok else 'MISS'}] {q} -> {files}")

    hit_at_3 = hits / len(EVAL_QUESTIONS)
    print(f"\nIndexed chunks: {n_chunks} | RAG hit@3: {hits}/{len(EVAL_QUESTIONS)} ({hit_at_3:.1%})")
    db.close()


if __name__ == "__main__":
    main()