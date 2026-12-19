# Carbon Audio Studio

**Windows için yerel dip ses temizleme ve ses düzenleme programı** · Oynucaz TV

Fan sesini, elektrik uğultusunu ve küçük tıklamaları azaltın. Aynı bölümü işlemden önce ve sonra dinleyin. Dilerseniz videonun görüntüsünü koruyup temizlenen sesi yeniden ekleyin.

[Kurulum](#kurulum) · [İlk deneme](#ilk-deneme) · [English](#english) · [Modeller](docs/MODELS.md) · [Lisans](LICENSE)

## Neler yapabilirsiniz?

- **Temizleme** — DPDFNet ile konuşma izolasyonu, 50/60 Hz uğultu filtresi, tıklama ve nefes sesi azaltma.
- **Dinleme ve düzenleme** — Dalga biçimi ve spektrogram üzerinde seçim yapma, kırpma, sessize alma ve geri alma.
- **Ses seviyesi** — Ekolayzır, sıkıştırma, LUFS hedefi ve tepe sınırlayıcı.
- **Dosyalar** — Mikrofon kaydı, tek dosya veya toplu işlem. WAV, FLAC, MP3 ve M4A olarak dışa aktarma. Süreyi değiştirmediğiniz uyumlu videolar için MP4 seçeneği.

## Kurulum

Windows x64 üzerinde [Python 3.13](https://www.python.org/downloads/windows/), [Node.js 24](https://nodejs.org/) ve [FFmpeg](https://ffmpeg.org/download.html) kurun. Yeni bir PowerShell açın. `ffmpeg` ve `ffprobe` komutları çalışmalı.

Kaynak paketini bir klasöre çıkarın. PowerShell'de bu dosyanın bulunduğu klasörde aşağıdaki komutları çalıştırın.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/fetch_assets.py --only silero dpdfnet8
npm.cmd ci --prefix desktop
npm.cmd --prefix desktop start
```

İlk kurulum ve Electron'un ilk açılışı internet bağlantısı gerektirir. Sonraki açılışlar için proje klasöründe yalnızca `npm.cmd --prefix desktop start` komutunu çalıştırın. İsteğe bağlı MossFormer2 modeli için [ayrı kurulum yönergesini](docs/MODELS.md) izleyin.

## İlk deneme

1. **Dip Sesli & Cızırtılı Test Kaydı Yükle** düğmesiyle örnek oluşturun veya kendi kaydınızın bir kopyasını açın.
2. **Doğal Dip Ses & Cızırtı Temizle** profilini seçin. Önce konuşmanın ve bir sessizliğin birlikte duyulduğu kısa bir bölümü dinleyin.
3. Temizliği uygulayıp iki sürümü karşılaştırın. Sözcük sonları kesiliyorsa izolasyon ve nefes azaltmayı düşürün. Sonucu yeni bir dosyaya kaydedin.

### Gizlilik ve sınırlar

Ses bilgisayarınızda işlenir. Masaüstü arayüzü, aynı bilgisayardaki Python servisine her açılışta yenilenen bir oturum anahtarıyla bağlanır. Kaydın geçici kopyaları Windows geçici klasöründe `carbon_audio_studio_local_sessions` altında kalabilir. Program her açılışta 18 saatten eski oturum klasörlerini temizlemeyi dener. Özel ayarlar `checkpoints/user_presets.json` içinde saklanır.

Konuşma izolasyonu müziği ve üst üste konuşan sesleri de etkileyebilir. Uzun kayıtlar daha fazla bellek ister. Modeller eksikse bazı yapay zekâ işlemleri atlanır. Model dosyalarını aşağıdaki komutla doğrulayın.

```powershell
.\.venv\Scripts\python.exe scripts/fetch_assets.py --only silero dpdfnet8 --check
```

## Uğultu filtresi nasıl ölçüldü?

Dört saniyelik yapay sinyalde 1.000 Hz'lik bir tona 50 ve 100 Hz uğultu eklendi. Filtrenin başlangıç ve bitiş etkilerini dışarıda bırakmak için ortadaki iki saniyenin genliği ölçüldü.

| Bileşen | Önce | Sonra | Değişim |
|---|---:|---:|---:|
| 50 Hz uğultu | 0,150000 | 0,000566 | −48,47 dB |
| 100 Hz harmonik | 0,050000 | 0,000006 | −78,72 dB |
| 1.000 Hz referans | 0,250000 | 0,249999 | < 0,01 dB |

Bu ölçüm yalnızca sabit frekanslı uğultu filtresini sınar. Gerçek konuşma kayıtlarında sonuç mikrofona, ortama ve ayarlara bağlıdır. [Test kodu](tests/test_audio.py) aşağıdaki test komutuyla aynı ölçümü tekrarlar.

## English

Carbon Audio Studio is a Windows desktop editor for reducing background noise in speech recordings. It uses an Electron interface in Turkish and a local Python audio engine. Compare the original and processed audio, inspect a spectrogram, edit a selection, or export a copy. A video export can reuse the source video stream if the timeline is unchanged.

**Quick start** — Install 64-bit Python 3.13, Node.js 24 and FFmpeg with FFprobe on your PATH. Run the PowerShell block under [Kurulum](#kurulum) from the source directory. The two downloaded ONNX models enable speech detection and DPDFNet denoising. The first launch downloads Electron. See [Model setup](docs/MODELS.md) for optional model choices. Recordings are processed locally. Temporary audio can remain on disk until a later launch.

### Tests and contributions

The test suite generates its own signals. It starts a temporary loopback service to test reading, processing and exporting a WAV file. Set the model directory as shown to include the two ONNX integration tests.

```powershell
$env:CARBON_TEST_MODEL_DIR = (Resolve-Path .\bin).Path
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Bug reports are welcome. Include your Windows version, Python and Node.js versions, file format, selected preset, and steps to reproduce. Try the built-in demo first. Remove personal filenames, local paths and private recordings from reports. For changes to audio processing, include a small test with a generated signal.

## Lisans / License

Copyright © 2026 Oynucaz TV. Carbon Audio Studio source code is available under the [MIT License](LICENSE). The [third-party notices](THIRD_PARTY.md) cover separately obtained models, libraries and tools.
