"""Telegram alert — gửi ảnh + mô tả vi phạm. Mock mode in ra console."""
from concurrent.futures import ThreadPoolExecutor

import requests


class TelegramAlerter:
    def __init__(self, token="", chat_id="", mock=True):
        self.token = token
        self.chat_id = chat_id
        self.mock = mock or not (token and chat_id)
        # 1 luồng nền: mạng chậm không chặn vòng lặp frame; thoát tiến trình vẫn chờ gửi xong.
        self._pool = None if self.mock else ThreadPoolExecutor(max_workers=1)

    def send(self, text, image_path=None):
        if self.mock:
            print(f"[TELEGRAM MOCK] {text}" + (f" | image: {image_path}" if image_path else ""))
            return True
        self._pool.submit(self._post, text, image_path)
        return True  # chỉ nghĩa là đã xếp hàng; lỗi gửi in ở [TELEGRAM FAIL]

    def _post(self, text, image_path):
        base = f"https://api.telegram.org/bot{self.token}"
        try:
            requests.post(f"{base}/sendMessage", json={"chat_id": self.chat_id, "text": text},
                          timeout=10).raise_for_status()
            if image_path:
                with open(image_path, "rb") as f:
                    requests.post(f"{base}/sendPhoto", data={"chat_id": self.chat_id},
                                  files={"photo": f}, timeout=15).raise_for_status()
        except Exception as e:
            # Không in str(e): thông báo lỗi của requests chứa URL có token.
            print(f"[TELEGRAM FAIL] {type(e).__name__}")
