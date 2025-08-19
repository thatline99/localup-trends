from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import os
import asyncio

from text_processor import TextProcessor
from sentiment_analyzer import SentimentAnalyzer
from kakao_collector import KakaoCollector

app = FastAPI(title="지역 키워드 분석 API", version="1.0.0")

# 요청 모델
class KeywordAnalysisRequest(BaseModel):
    area_name: str  # 시도명 (예: "경기도", "전라남도", "서울특별시")
    sigungu_name: str  # 시군구명 (예: "수원시 장안구", "여수시", "강남구")
    kakao_api_key: str
    page_cap: int = 12
    size: int = 50
    top_k: int = 10

# 응답 모델
class KeywordResult(BaseModel):
    keyword: str
    score: float
    sentiment: str
    sentiment_scores: Dict[str, float]

class AnalysisResponse(BaseModel):
    area_name: str
    sigungu_name: str
    full_region: str  # 전체 지역명 조합
    total_documents: int
    keywords: List[KeywordResult]
    overall_sentiment: Dict[str, float]

@app.get("/")
async def root():
    return {"message": "지역 키워드 분석 API", "version": "1.0.0"}

@app.post("/analyze/keywords", response_model=AnalysisResponse)
async def analyze_keywords(request: KeywordAnalysisRequest):
    """지역 키워드 분석 및 감성 분석"""
    
    try:
        # 지역명 조합 생성
        full_region = f"{request.area_name} {request.sigungu_name}".strip()
        
        # 모듈 초기화
        text_processor = TextProcessor()
        sentiment_analyzer = SentimentAnalyzer()
        
        # 카카오 API를 통한 문서 수집
        async with KakaoCollector(request.kakao_api_key) as collector:
            print(f"'{full_region}' 지역 문서 수집 시작...")
            
            # 문서 수집
            documents = await collector.collect_documents(
                area_name=request.area_name,
                sigungu_name=request.sigungu_name,
                page_cap=request.page_cap,
                size=request.size
            )
            
            # 문서 필터링
            filtered_docs = collector.filter_documents(documents, text_processor)
            
            # 텍스트 추출
            texts = collector.extract_text_from_documents(filtered_docs)
            
            if not texts:
                raise HTTPException(status_code=404, detail="수집된 문서가 없습니다.")
            
            print(f"총 {len(texts)}개 문서에서 키워드 추출 중...")
            
            # 키워드 추출 (전체)
            all_keywords = text_processor.extract_keywords_tfidf(
                documents=texts,
                region=full_region,
                top_k=None  # 전체 키워드 추출
            )
            
            if not all_keywords:
                raise HTTPException(status_code=500, detail="키워드 추출에 실패했습니다.")
            
            print(f"{len(all_keywords)}개 키워드 추출 완료")
            
            # 전체 키워드에 대한 통합 감성 분석
            all_keyword_texts = []
            for keyword, _ in all_keywords:
                # 각 키워드가 포함된 문서들의 텍스트 수집
                for text in texts:
                    if keyword in text:
                        all_keyword_texts.append(text)
            
            # 전체 키워드 관련 텍스트에 대한 감성 분석
            if all_keyword_texts:
                overall_sentiment = sentiment_analyzer.analyze_documents_sentiment(all_keyword_texts)
            else:
                overall_sentiment = sentiment_analyzer.analyze_documents_sentiment(texts)
            
            # 상위 10개 키워드만 결과로 표시
            top_keywords = all_keywords[:request.top_k]
            keyword_results = []
            for keyword, score in top_keywords:
                keyword_results.append(KeywordResult(
                    keyword=keyword,
                    score=score,
                    sentiment="",  # 개별 감성은 빈 문자열
                    sentiment_scores={"positive": 0.0, "negative": 0.0, "neutral": 0.0}  # 개별 점수는 0
                ))
            
            # 결과 출력
            print(f"\n=== {full_region} 키워드 분석 결과 ===")
            print(f"총 문서 수: {len(texts)}")
            print(f"추출된 전체 키워드 수: {len(all_keywords)}개")
            print(f"전체 키워드 감성 분포:")
            print(f"  긍정: {overall_sentiment['positive']:.1%}")
            print(f"  부정: {overall_sentiment['negative']:.1%}")
            print(f"  중립: {overall_sentiment['neutral']:.1%}")
            print(f"\n상위 {request.top_k}개 주요 키워드:")
            
            for i, result in enumerate(keyword_results, 1):
                print(f"{i:2d}. {result.keyword:15s} (점수: {result.score:.3f})")
            
            return AnalysisResponse(
                area_name=request.area_name,
                sigungu_name=request.sigungu_name,
                full_region=full_region,
                total_documents=len(texts),
                keywords=keyword_results,
                overall_sentiment=overall_sentiment
            )
            
    except Exception as e:
        print(f"분석 중 오류 발생: {e}")
        raise HTTPException(status_code=500, detail=f"분석 중 오류가 발생했습니다: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
