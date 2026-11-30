
from fastapi import APIRouter, HTTPException

from backend.app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from backend.app.services.prediction_service import (
    prediction_service
)

router = APIRouter()


@router.post(
    "/api/v1/predict/single",
    response_model=PredictionResponse
)
def predict_single(request: PredictionRequest):

    try:
        result = prediction_service.predict_both(
            request.features
        )

        return result

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction service failed."
        ) from exc
