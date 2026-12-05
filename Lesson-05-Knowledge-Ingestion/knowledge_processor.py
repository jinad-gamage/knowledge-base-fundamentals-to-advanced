import re

from models import ExtractedKnowledge

ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL",
    "postgresql db": "PostgreSQL", "postgresql database": "PostgreSQL",
    "auth service": "Authentication Service", "authentication service": "Authentication Service",
    "payment service": "Payment Service", "backend team": "Backend Team",
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def resolve_entity(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip()
    return ALIASES.get(name.casefold(), name)


def process_knowledge(knowledge: ExtractedKnowledge, source_text: str,
                      chunk_number: int = 1) -> dict:
    """Check evidence in this chunk, not in some other part of the document."""
    entities, relationships, rejected, seen = {}, [], [], set()
    for entity in knowledge.entities:
        name = resolve_entity(entity.name)
        key = name.casefold()
        if key in entities and entities[key]["type"] != entity.type:
            raise ValueError(f"Conflicting entity types for {name}")
        entities.setdefault(key, {"name": name, "type": entity.type})
    for relation in knowledge.relationships:
        subject = resolve_entity(relation.subject).casefold()
        obj = resolve_entity(relation.object).casefold()
        reason = None
        if subject not in entities or obj not in entities:
            reason = "Relationship endpoint missing from entities"
        elif relation.evidence not in source_text:
            reason = "Exact evidence quotation not found in source chunk"
        if reason:
            rejected.append({**relation.model_dump(), "reason": reason, "chunk_number": chunk_number})
            continue
        identity = (subject, relation.predicate, obj)
        if identity in seen:
            continue
        seen.add(identity)
        relationships.append({"subject": entities[subject]["name"], "predicate": relation.predicate,
                              "object": entities[obj]["name"], "evidence": relation.evidence,
                              "status": "candidate", "chunk_number": chunk_number})
    return {"summary": knowledge.summary, "category": knowledge.category,
            "keywords": sorted({normalize_text(word) for word in knowledge.keywords}),
            "entities": list(entities.values()), "relationships": relationships,
            "rejected_relationships": rejected}


def merge_knowledge(chunks: list[dict]) -> dict:
    """Merge overlapping chunks while retaining each accepted fact's provenance."""
    entities, relationships = {}, {}
    for chunk in chunks:
        for entity in chunk["entities"]:
            key = entity["name"].casefold()
            if key in entities and entities[key]["type"] != entity["type"]:
                raise ValueError(f"Conflicting entity types across chunks: {entity['name']}")
            entities.setdefault(key, entity)
    for chunk in chunks:
        for relation in chunk["relationships"]:
            subject, obj = relation["subject"].casefold(), relation["object"].casefold()
            key = (subject, relation["predicate"], obj)
            fact = relationships.setdefault(key, {
                "subject": entities[subject]["name"], "predicate": relation["predicate"],
                "object": entities[obj]["name"], "status": "candidate", "evidence": [],
            })
            evidence = {"quote": relation["evidence"], "chunk_number": relation["chunk_number"]}
            if evidence not in fact["evidence"]:
                fact["evidence"].append(evidence)
    return {"summary": "\n\n".join(dict.fromkeys(chunk["summary"] for chunk in chunks)),
            "categories": sorted({chunk["category"] for chunk in chunks}),
            "keywords": sorted({word for chunk in chunks for word in chunk["keywords"]}),
            "entities": list(entities.values()), "relationships": list(relationships.values()),
            "rejected_relationships": [item for chunk in chunks for item in chunk["rejected_relationships"]]}
