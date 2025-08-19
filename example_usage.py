import asyncio
import json
from text_processor import TextProcessor
from sentiment_analyzer import SentimentAnalyzer
from kakao_collector import KakaoCollector


async def example_analysis():
    """사용 예시: 지역 키워드 분석"""
    
    # 카카오 API 키 입력 (실제 사용 시 환경변수나 설정 파일 사용 권장)
    api_key = input("카카오 API 키를 입력하세요: ")
    area_name = input("시도명을 입력하세요 (예: 경기도, 전라남도, 서울특별시): ")
    sigungu_name = input("시군구명을 입력하세요 (예: 수원시 장안구, 여수시, 강남구): ")
    
    # 모듈 초기화
    text_processor = TextProcessor()
    sentiment_analyzer = SentimentAnalyzer()
    
    try:
        # 카카오 API를 통한 문서 수집
        full_region = f"{area_name} {sigungu_name}".strip()
        async with KakaoCollector(api_key) as collector:
            print(f"'{full_region}' 지역 문서 수집 시작...")
            
            # 문서 수집
            documents = await collector.collect_documents(
                area_name=area_name,
                sigungu_name=sigungu_name,
                page_cap=5,  # 테스트용으로 적게 설정
                size=20
            )
            
            # 문서 필터링
            filtered_docs = collector.filter_documents(documents, text_processor)
            
            # 텍스트 추출
            texts = collector.extract_text_from_documents(filtered_docs)
            
            if not texts:
                print("수집된 문서가 없습니다.")
                return
            
            print(f"총 {len(texts)}개 문서에서 키워드 추출 중...")
            
            # 키워드 추출 (전체)
            all_keywords = text_processor.extract_keywords_tfidf(
                documents=texts,
                region=full_region,
                top_k=None  # 전체 키워드 추출
            )
            
            if not all_keywords:
                print("키워드 추출에 실패했습니다.")
                return
            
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
            
            # 결과 출력
            print(f"\n=== {full_region} 키워드 분석 결과 ===")
            print(f"총 문서 수: {len(texts)}")
            print(f"추출된 전체 키워드 수: {len(all_keywords)}개")
            print(f"전체 키워드 감성 분포:")
            print(f"  긍정: {overall_sentiment['positive']:.1%}")
            print(f"  부정: {overall_sentiment['negative']:.1%}")
            print(f"  중립: {overall_sentiment['neutral']:.1%}")
            print(f"\n상위 10개 주요 키워드:")
            
            top_keywords = all_keywords[:10]
            for i, (keyword, score) in enumerate(top_keywords, 1):
                print(f"{i:2d}. {keyword:15s} (점수: {score:.3f})")
            
            # JSON 형태로도 저장
            result = {
                "area_name": area_name,
                "sigungu_name": sigungu_name,
                "full_region": full_region,
                "total_documents": len(texts),
                "total_keywords": len(all_keywords),
                "overall_sentiment": overall_sentiment,
                "top_keywords": [
                    {
                        "keyword": keyword,
                        "score": score
                    }
                    for keyword, score in top_keywords
                ]
            }
            
            # 결과 파일로 저장
            filename = f"analysis_result_{full_region.replace(' ', '_')}.json"
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            
            print(f"\n결과가 '{filename}' 파일에 저장되었습니다.")
            
    except Exception as e:
        print(f"분석 중 오류 발생: {e}")


if __name__ == "__main__":
    asyncio.run(example_analysis())