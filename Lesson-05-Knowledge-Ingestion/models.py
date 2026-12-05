from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
EntityType = Literal["Microservice", "Database", "Team", "Person", "Framework",
                     "Language", "Tool", "Platform", "API", "Other"]
PredicateType = Literal["USES", "MAINTAINED_BY", "DEPENDS_ON", "MANAGED_BY",
                        "DEVELOPED_WITH", "DEPLOYS", "RUNS_ON", "EXPOSES", "MAINTAINS"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Entity(StrictModel):
    name: Text
    type: EntityType


class Relationship(StrictModel):
    subject: Text
    predicate: PredicateType
    object: Text
    evidence: Text


class ExtractedKnowledge(StrictModel):
    summary: Text
    category: Text
    keywords: list[Text]
    entities: list[Entity]
    relationships: list[Relationship]
