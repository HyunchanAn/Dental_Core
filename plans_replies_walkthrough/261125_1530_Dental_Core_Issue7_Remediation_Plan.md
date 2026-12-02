# [ 261125 1530 랩탑 개발팀 ] (Dental_Core#7 스키마 라운드트립 보존 및 호환성 정합화 실행 계획서)

## 1. 대상 이슈 및 위치

- 대상 이슈: [Dental_Core#7](https://github.com/HyunchanAn/Dental_Core/issues/7) (`[P1][스키마] PanoramaHiTLDocument 라운드트립 필드 보존, geometry.py 호환성 및 README 현행화`)
- 상위 Umbrella: [Dental_000#18](https://github.com/HyunchanAn/Dental_000/issues/18) (`Dental_000/plans_replies_walkthrough/261125_1530_Dental_Series_Remediation_Umbrella_Plan.md` Track 1)
- 실행 우선순위: 1순위 (후속 브리지 `012`/`013`, `Dental_Panoramic_Reader`, `Dental_015`의 공통 계약 기반)

---

## 2. 즉시 실행 가능 작업 (`[READY]`)

### 2.1 `dental_core/schemas/panorama_contract.py` 라운드트립 필드 보존
- 대상 라인: `316-443`, `527-555`, `644-677`
- 작업 내용:
  - 직렬화/역직렬화(`to_dict` / `from_dict` / 스키마 변환) 과정에서 유실되는 필드 보존 확장:
    - `impacted_teeth` (`Dental_009` 연동)
    - `periapicalLesions[].lesionSubtype` (`Dental_012` 연동)
    - `isolatedAnatomicalSuspicion`
    - `restorations[].rawClass` (`Dental_013` 연동)
  - `category="restoration"` 병변의 `rct_associated` 직렬화/역직렬화 누락 수정 (`Dental_013`/`Dental_015` 정합화).
  - `clinical_status` 및 기본 `label` 문자열 규약을 `Dental_002`/`Dental_012`와 일치하도록 통일.

### 2.2 `dental_core/utils/geometry.py` 호환성 보강
- 대상 라인: `13-37`
- 작업 내용:
  - `map_lesions_to_fdi` 반환 딕셔너리에 `"confidence"` 키를 포함하도록 수정 (`Dental_Panoramic_Reader/core/pipeline.py` 호환).
  - 빈 입력 리스트/빈 좌표 방어 로직 추가.

### 2.3 단위 테스트 및 문서 정합화
- `tests/test_panorama_contract.py`에 위 유실 필드 라운드트립 검증 및 `rct_associated` 직렬화 테스트 케이스 추가.
- `tests/test_geometry.py`(또는 기존 geometry 테스트)에 `"confidence"` 키 및 빈 입력 케이스 추가.
- `README.md` L44 테스트 항목 및 총 테스트 수(`15 passed` + 신규 추가분) 현행화.

---

## 3. `[FREEZE]` 보류 항목 (오너 승인 필요)

| 항목 | 상태 | 동결 사유 및 오너(안현찬) 역할 |
| :--- | :--- | :--- |
| `README.md` L63 설치 태그 정책 (`@v0.1.0` -> `@main` vs `v0.2.0` 릴리스 태그) | `[FREEZE / 오너 승인 필요]` | 기존 `@v0.1.0` 태그를 브랜치 기준(`@main`)으로 전환할지, 이번 스키마 확장 반영 후 공식 `v0.2.0` 태그를 신규 릴리스할지 오너의 버전 관리 정책 결정이 필요함. |

---

## 4. 검증 기준

- 로컬 검증: `pytest tests -v` 전수 통과.
- 원격 검증: `main` 반영 후 GitHub Actions CI 통과 확인 (`gh run list`).
---

# [ 261202 1008 안현찬 ] ([CLOSED] 작업 완료 확인 및 종결 승인)

- 본 계획서의 모든 구현·테스트·원격 CI 검증 및 관련 GitHub 이슈 종결을 확인하고 문서를 `[CLOSED]` 처리함.
