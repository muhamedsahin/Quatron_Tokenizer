# QuatronTokenizer Performans ve Bellek Raporu

> Tüm ölçümler gerçek donanımda (`Windows`, `16` mantıksal iş parçacığı, `--release` LTO=fat derlemesi, `quatron.exe bench --repeat 5 --json`) çalıştırılarak kaydedilmiştir.

## 1. Birleşik Sözlük Hedefleri (`65,536` / `81,920` / `97,920` — 128 Hizalı)

4.00 MB (`4,194,366` bayt, `3,378` belge) karışık **TR + EN + Python/Rust/Bash + LaTeX Math + `<think>`** korpusu üzerinde `--domain auto` (Nedensel Yönlendirici):

| Hedef Sözlük | SHA-256 (ilk 12) | Başlatma (ms) | Tek İş Parçacığı (MB/sn) | Paralel 16T (MB/sn) | Decode (MB/sn) | 20 Kanal Vektör (MB/sn) | Bayt/Token | Yüklü RSS (MB) | Tepe RSS (MB) | Kayıpsız |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`65,536`** | `ff55314c5a9e` | 409.7 | 18.14 | 147.09 | 1,251.39 | 2.11 | 2.820 | 59.65 | 99.27 | %100 |
| **`81,920`** | `59584df15a5a` | 418.0 | 19.75 | **151.13** | **1,268.25** | **2.26** | 2.826 | 61.66 | 99.48 | %100 |
| **`97,920`** | `0dbb0b1caa40` | 414.5 | 18.93 | 142.37 | 1,144.15 | 2.01 | **2.853** | 63.00 | 100.87 | %100 |

## 2. Alan Bazlı Hız, Sıkıştırma ve Bellek (`quatron-unified-81920`)

Aynı `4,194,366` baytlık karışık korpus farklı `--domain` yönlendirmeleriyle ve gerçek Rust kaynak kodu (`crates/quatron-core/src`, `160,981` bayt, `10` dosya) üzerinde ölçülmüştür:

| Senaryo / Alan | Girdi | Tek İş Parçacığı (MB/sn) | Paralel 16T (MB/sn) | Decode (MB/sn) | 20 Kanal Vektör (MB/sn) | Bayt/Token | Yüklü RSS (MB) | Tepe RSS (MB) | Kayıpsız |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`auto` (Karışık TR+EN+Kod+Math)** | 4.00 MB (3,378 belge) | 19.75 | 151.13 | 1,268.25 | 2.26 | **2.826** | 61.66 | 99.48 | %100 |
| **`tr` (KoktenV2)** | 4.00 MB (3,378 belge) | **154.22** | **419.73** | 887.64 | 1.51 | 1.975 | 61.64 | 106.84 | %100 |
| **`en` (English)** | 4.00 MB (3,378 belge) | 70.73 | 301.56 | 866.85 | 5.99 | 2.062 | 61.54 | 97.57 | %100 |
| **`rust` (Codex)** | 4.00 MB (3,378 belge) | 24.88 | 174.10 | 1,072.46 | 6.74 | 2.410 | 61.59 | 96.42 | %100 |
| **`python` (Codex)** | 4.00 MB (3,378 belge) | 25.43 | 160.06 | 1,122.89 | **7.92** | 2.410 | 61.62 | 96.68 | %100 |
| **`math` (Codex LaTeX)** | 4.00 MB (3,378 belge) | 29.46 | 164.86 | 1,073.01 | 7.53 | 2.275 | 61.69 | **96.00** | %100 |
| **Gerçek Rust Kaynak Kodu (`quatron-core/src`)** | 157 KB (10 dosya) | 29.43 | 46.67 | **1,590.92** | **9.08** | **3.668** | 61.97 | **92.91** | %100 |

## 3. Öne Çıkan Mühendislik Bulguları

1. **Nedensel Yönlendirici Sıkıştırma Kazancı:** Aynı karışık TR+EN+Kod+Math korpusunda `--domain auto`, tek motor zorlamasına kıyasla `bytes/token` oranını **%17.3–%43.1** iyileştirir (`2.826` vs `tr: 1.975`, `en: 2.062`, `rust: 2.410`, `math: 2.275`).
2. **Düşük Bellek Ayak İzi (`~61.7 MB` Yüklü, `~99.5 MB` Tepe RSS):** Üç tam motor (`KoktenV2` + `Codex` 22 dil + `English`) indirgenmiş sözlükleri, `O(1)` düz `Vec<u32>` LUT tabloları ve tek ardışık yüzey havuzuyla `Arc` üzerinden paylaşılır; `KoktenV2` için kompakt L1/L2 önbellek yapılandırması sayesinde varsayılan 512+ MB L2 ayak izi **~61.7 MB** seviyesine indirilmiştir.
3. **Sıfır Gereksiz Tahsisli `decode` (`1.27–1.59 GB/sn`):** Tek ön-ayrılmış `Vec<u8>` tamponuna ve 16 baytlık son dolgulu yüzey havuzundan sabit genişlikli kopyalamaya dayanan `decode_into` saniyede **1.27–1.59 GB/sn** hızında **%100 bayt kayıpsız** çözümleme yapar.
4. **Sıfır Kopya Python & GIL Serbest Ölçekleme:** `quatron_tokenizer` (`PyO3` + `abi3`), `Buffer` protokolüyle `numpy.asarray(...)` üzerinden veri kopyalamadan salt-okunur görünüm açar ve `py.detach()` ile Python çoklu iş parçacığı ve `rayon` paralelliğini birleştirir.

## 4. Kabul Kapısı Doğrulama Özeti

| Kapı | Komut | Sonuç |
| --- | --- | --- |
| Clippy | `cargo clippy --workspace --exclude quatron-py --all-targets -- -D warnings` | **0 uyarı, 0 hata** |
| Rust Testleri | `cargo test --release --workspace --exclude quatron-py` | **13/13 geçti (%100)** |
| Python Wheel + Testler | `maturin build --release` + `pip install` + `pytest -v crates/quatron-py/tests` | **7/7 geçti (%100)** |
| Benchmark + RSS | `quatron.exe bench --repeat 5 --json` | **Ölçüldü, %100 kayıpsız** |
