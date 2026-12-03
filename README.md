# speech_course

MIPT, autumn 2026


| #   | Date  | Description                                                         | Materials                                                                                                                                                                                                                                                                                                               |
| --- | ----- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | 03.09 | Introduction. Speech Processing Tasks                               | [slides](https://docs.google.com/presentation/d/19lG7_hQXA6wc1qsVaNAq4dsYFChCcOXBvMq5qhZvsME/), [recording](https://youtu.be/BB445XwXwEU)                                                                                                                                                                               |
| 2   | 10.09 | Digital Signal Processing, RIR, AEC                                 | [slides](https://docs.google.com/presentation/d/1xVfMSjVDjmoMYfanVQSZwbxYo8J_ZWmq8iTUaWTRH0s/), [recording](https://disk.yandex.ru/i/YRMw2T48ked2RA), [seminar](https://colab.research.google.com/github/georgygospodinov/speech_course/blob/2026/week02/dsp_basics.ipynb)                                              |
| 3   | 17.09 | STFT, Keyword Spotting                                              | [slides](https://docs.google.com/presentation/d/1x_DI6KG2jxatHpigzCisCpZnRVj_qG1w1mkJG0EJ6mQ/), [recording](https://disk.yandex.ru/i/XyqfEE-3CUpZMw) , [seminar](./week03/), **[HW](./week03/kws/)**                                                                                                                    |
| 4   | 24.09 | Speech Recognition: CTC, Beam Search, Rescoring                     | [slides](https://docs.google.com/presentation/d/1DasPJPzDmQCPOfxMQv_y4FJR2fzQNKFn-YszE7w9RJc), [recording](https://youtu.be/2shAMBK4ASY)                                                                                                                                                |
| 5   | 08.10 | Speech Recognition: Encoder-Decoder, Streaming, RNN-T, Decoder-only | [slides](https://docs.google.com/presentation/d/1octzcAZEMuAd_IhjCT0iY-z0Zx5cFHLWLHRww5YdV6k/), [recording](https://youtu.be/_ouCYN4y4fk), [seminar](https://colab.research.google.com/drive/13A1IFSOxTmj3QgT-N5U-USL1jC2cnpzh?), **[HW](./week05/README.md)**                                                          |
| 6   | 15.10 | Self-Supervised Learning: wav2vec2.0, HuBERT, BEST-RQ, GigaAM       | [slides](https://docs.google.com/presentation/d/1qSakkBwI-tveA28AVU-lVpBc-m8Vi__tsU1lB8TcDH8/), [recording](https://disk.yandex.ru/d/l_6ew_aXvLPVuw) |
| 7   | 22.10 | Speech Recognition: Semi-Supervised Learning, Data        | [slides](https://docs.google.com/presentation/d/1ThBsW0BwvcHvlNeU_vAbWefs8a0zFcOdWfjWXojrbkg/), [2025 recording](https://youtu.be/p54HHhDSmm8), [seminar](https://colab.research.google.com/github/georgygospodinov/speech_course/blob/2026/week07/seminar.ipynb) |
| 8   | 29.10 | Speaker Recognition: Embeddings, Angular Margin, EER              | [slides](https://docs.google.com/presentation/d/1a4f8ct41fs93llG1iuZOeq3f51bTDSPCVnx7CUMVvMg), [recording](https://disk.yandex.ru/i/LqAgpNlO-D0cFA), [seminar](https://colab.research.google.com/github/georgygospodinov/speech_course/blob/2026/week08/visualize.ipynb), **[HW](./week08/README.md)** |

## November and December

| Date | Topic | Materials |
| --- | --- | --- |
| Self-study | Voice activity detection, speaker diarization and speaker-attributed ASR | [2025 lecture](https://youtu.be/jUOGia7f6Y8), [slides](https://docs.google.com/presentation/d/1-ZRfxRXtpGYzzkaYEYIuM_O-_c_9K3Wc1vqHqvtmvq0), [2025 pyannote seminar](https://github.com/georgygospodinov/speech_course/blob/2025/week09/pyannote_diarization_seminar.ipynb) |
| Self-study | Audio-conditioned LLMs | [2025 lecture](https://www.youtube.com/watch?v=VNg9bmF9bK0&t=11s), [slides](https://docs.google.com/presentation/d/1kTkS9tHV6RUWlqP7LMmfRVZfn0-cfGcF-yy5iG0eJnw/) |
| 19.11 | AudioLLM seminar and homework walkthrough | [2026 seminar recording](https://disk.yandex.ru/i/FXQfV5TFVdPSDQ), [Ultravox seminar notebook](./week10/audiollm-seminar.ipynb), **[HW](./week10/README.md)** |
| Self-study | Speech synthesis | [2025 lecture on conventional TTS](https://youtu.be/K8Vwo7EESsM), [2025 lecture on recent advances in TTS](https://youtu.be/yqCB3bVXIlg) |
| 04.12 | Neural audio codecs and the Mini-Omni homework walkthrough | **[HW](./week13/README.md)** |

## Homework

| Assignment | What to do |
| --- | --- |
| [1. Keyword spotting](./week03/kws/README.md) | Train a keyword spotter with at most 10,000 parameters and one million multiply-accumulate operations per second of audio. Submit predictions to the [Kaggle competition](https://www.kaggle.com/competitions/keyword-spotting-mipt-2026). |
| [2. Streaming ASR](./week05/README.md) | Adapt the offline RNN-T for streaming with a mean word delay of at most 300 ms. Code, checkpoint, training log and report due 15 November. Oral defense by 27 November. |
| [3. Speaker recognition](./week08/README.md) | Train a speaker encoder with angular margin and evaluate it on speaker verification trials using equal error rate (EER). |
| [4. Audio-conditioned LLMs](./week10/README.md) | Build an audio question-answering dataset, train an audio adapter and evaluate a pretrained model on spoken questions. |
| [5. Speech synthesis with Mini-Omni](./week13/README.md) | Implement KV caching, batched inference and speech generation for a supplied text. **Due 18 December 2026.** |

## Previous versions

- [2025](https://github.com/georgygospodinov/speech_course/tree/2025)
- [2024](https://github.com/georgygospodinov/speech_course/tree/2024)
- [2023](https://github.com/georgygospodinov/speech_course/tree/2023)

