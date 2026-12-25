# Kısa sinyal şartı: kör test sonucu (test7)

Tek bakış, 8000 yeni olay, hatalı olay yok. Dört ölçütün dördü geçti. Plan: `2026-12-25-kisa-sinyal-sarti.md`; sayılar: `benchmark/microlens_results/test7_result.json`.

| Ölçüt | Sonuç |
|---|---|
| 1. Gerçek TESS parlamasında azalma ≥ %60 | %93 (parlama başına 0,0026 → 0,00018; 14 → 1 olay) |
| 2. BinML parlamasında azalma ≥ %60 | %87 (0,099 → 0,013; 58 → 17 olay) |
| 3. Yayın ölçütünü geçen serbest gezegenlerin ≥ 0,60'ı aday | 0,723 (%95: 0,672–0,772), 292 olay |
| 4. BinML tek merceklerinde kısa sinyal ≤ 0,01 | 0,002 (2/1000) |

## Bedeli ve sınırları
- Şart, 500 serbest gezegende kısa sinyal adayını 276'dan 180'e indirdi: etiketli gezegenlerin %35'i ZAYIF KISA SİNYAL oldu. Silinmezler, ayrı listede dururlar.
- Ölçütü geçenlerde tarama ağırlıklı aday oranı 0,408; ağırlıksız 0,723'ten belirgin düşük. Roman beklentisi için ağırlıklı değer kullanılmalı.
- TESS "sonra" oranı tek olaya dayanır (%95: 0–0,0006). Yüzde azalma bu yüzden kabaca bilinir.
- TESS parlamaları test6 ile aynı yıldızlardan gelir; tam bağımsız değildir.
- Tek merceklerdeki 2 yanlış sinyal ve 7 yanlış "bağlı" etiketi şarttan etkilenmedi.
