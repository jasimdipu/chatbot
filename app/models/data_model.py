from pydantic import BaseModel, Field
from typing import Optional


class DataIOParamModel(BaseModel):
    bot_id: str
    org_id: str
    url: str
    site_type: Optional[str] = ""
    language: str
    created_by: Optional[str] = ""
    source_id: Optional[str] = ""
    active_model: Optional[str] = "gpt"

class TrainIOParamModel(BaseModel):
    """Enhanced training parameters model with memory optimization options."""
    org_id: str
    bot_id: str
    site_type: str
    language: str
    batch_size: Optional[int] = Field(default=32, ge=1, le=128, description="Batch size for processing (1-128)")
    max_length: Optional[int] = Field(default=512, ge=128, le=1024, description="Maximum sequence length (128-1024)")
    force_cpu: Optional[bool] = Field(default=False, description="Force CPU usage instead of GPU")
    memory_optimization: Optional[str] = Field(default="auto",
                                               description="Memory optimization level: auto, conservative, aggressive")
