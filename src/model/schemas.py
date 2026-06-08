# src/model/schemas.py
from pydantic import BaseModel, Field
from typing import Optional

class ISGReportInput(BaseModel):
    """Kullanıcıdan veya ajanlardan gelecek ham İSG metni şeması"""
    text: str = Field(
        ..., 
        description="İş sağlığı ve güvenliği ihlali veya kaza bildirim metni",
        examples=["İnşaat sahasında yüksekten düşme sonucu işçinin sağ ayak bileği burkuldu."]
    )

class ISGReportOutput(BaseModel):
    """Yapay zeka (NLP) modelimizin cümleden çıkaracağı anlamlı etiketlerin şeması"""
    text: str = Field(..., description="Analiz edilen orijinal metin")
    event_type: str = Field(..., description="Tahmin edilen kaza / olay türü (Örn: Yüksekten Düşme)")
    body_part: Optional[str] = Field(None, description="Yaralanan veya etkilenen uzuv/vücut bölgesi")
    cause: Optional[str] = Field(None, description="Kazaya veya ihlale neden olan ana unsur/ekipman")
    confidence_score: float = Field(
        ..., 
        description="Yapılan tahminin yapay zeka tarafından güven skoru (0.0 - 1.0 arası)",
        ge=0.0,
        le=1.0
    )