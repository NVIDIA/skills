# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify the RemoteControl transport used for GPU capture with mocked HTTP connections."""

from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ue_profile_common as common  # noqa: E402


class HttpJsonTests(unittest.TestCase):
    def setUp(self):
        self.http = self.enterContext(mock.patch.object(common.http.client, "HTTPConnection"))
        self.https = self.enterContext(mock.patch.object(common.http.client, "HTTPSConnection"))
        self.connection = self.http.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = b'{"ok":true}'

    def test_http_request_preserves_json_method_path_query_and_timeout(self):
        result = common.http_json(
            "PUT", "http://127.0.0.1:30010/remote/object/call?mode=test",
            {"Command": "ProfileGPU"}, 2.5,
        )
        self.assertEqual(result, {"ok": True})
        self.http.assert_called_once_with("127.0.0.1", port=30010, timeout=2.5)
        self.connection.request.assert_called_once_with(
            "PUT", "/remote/object/call?mode=test", body=b'{"Command":"ProfileGPU"}',
            headers={"Content-Type": "application/json"},
        )
        self.connection.close.assert_called_once_with()
        self.https.assert_not_called()

    def test_https_uses_https_transport_and_empty_path_defaults_to_root(self):
        connection = self.https.return_value
        connection.getresponse.return_value.status = 204
        connection.getresponse.return_value.read.return_value = b""
        self.assertIsNone(common.http_json("GET", "https://[::1]:30010", None, 3.0))
        self.https.assert_called_once_with("::1", port=30010, timeout=3.0)
        connection.request.assert_called_once_with("GET", "/", body=None, headers={})
        connection.close.assert_called_once_with()
        self.http.assert_not_called()

    def test_unsupported_or_ambiguous_urls_fail_before_opening_a_connection(self):
        for url in (
            "file:///example.json", "ftp://example.com/data", "data:application/json,{}",
            "custom://example.com/data", "//example.com/remote/info", "/remote/info",
            "http:///remote/info", "http://user:password@example.com/remote/info",
            "http://example.com/remote/info#fragment",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                common.http_json("GET", url, None, 1.0)
        self.http.assert_not_called()
        self.https.assert_not_called()

    def test_redirects_fail_without_contacting_the_location(self):
        for status, location in (
            (301, "file:///example.json"),
            (302, "ftp://example.com/data"),
            (307, "https://example.com/remote/info"),
            (308, "http://example.com/remote/info"),
        ):
            with self.subTest(status=status, location=location):
                self.http.reset_mock()
                self.response.status = status
                self.response.reason = "Redirect"
                self.response.getheader.return_value = location
                self.response.read.return_value = b"redirect refused"
                with self.assertRaisesRegex(RuntimeError, f"{status} Redirect: redirect refused"):
                    common.http_json("GET", "http://127.0.0.1:30010/remote/info", None, 1.0)
                self.http.assert_called_once_with("127.0.0.1", port=30010, timeout=1.0)
                self.connection.request.assert_called_once()
                self.connection.close.assert_called_once_with()
                self.https.assert_not_called()

    def test_http_error_retains_status_and_bounded_response_body(self):
        self.response.status = 403
        self.response.reason = "Forbidden"
        self.response.read.return_value = b"x" * 600
        with self.assertRaises(RuntimeError) as raised:
            common.http_json("GET", "http://127.0.0.1:30010/remote/info", None, 1.0)
        self.assertEqual(str(raised.exception), "403 Forbidden: " + "x" * 500)
        self.connection.close.assert_called_once_with()

    def test_transport_failures_are_reported_and_connection_is_closed(self):
        for error in (TimeoutError("timed out"), http.client.RemoteDisconnected("disconnected")):
            with self.subTest(error=type(error).__name__):
                self.connection.reset_mock()
                self.connection.request.side_effect = error
                with self.assertRaisesRegex(RuntimeError, str(error)):
                    common.http_json("GET", "http://127.0.0.1:30010/remote/info", None, 1.0)
                self.connection.close.assert_called_once_with()

    def test_invalid_json_does_not_leak_the_connection(self):
        self.response.read.return_value = b"not json"
        with self.assertRaises(json.JSONDecodeError):
            common.http_json("GET", "http://127.0.0.1:30010/remote/info", None, 1.0)
        self.connection.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
