import os
from pathlib import Path
import unittest
from unittest.mock import patch

from documind.auth import (
    authenticate_user,
    hash_password,
    validate_password_hash,
    verify_password,
)
from streamlit.testing.v1 import AppTest


class PasswordAuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.password = "Good-test-passphrase-2026!"
        self.password_hash = hash_password(self.password)

    def test_hash_verifies_password_and_rejects_wrong_password(self):
        self.assertTrue(verify_password(self.password, self.password_hash))
        self.assertFalse(verify_password("incorrect password", self.password_hash))

    def test_hash_uses_a_random_salt(self):
        another_hash = hash_password(self.password)

        self.assertNotEqual(self.password_hash, another_hash)
        self.assertTrue(verify_password(self.password, another_hash))

    def test_authentication_requires_matching_username_and_password(self):
        self.assertTrue(
            authenticate_user(
                "owner",
                self.password,
                "owner",
                self.password_hash,
            )
        )
        self.assertFalse(
            authenticate_user(
                "other",
                self.password,
                "owner",
                self.password_hash,
            )
        )

    def test_hash_creation_rejects_short_passwords(self):
        with self.assertRaisesRegex(ValueError, "at least 12"):
            hash_password("short")

    def test_hash_configuration_is_validated(self):
        with self.assertRaisesRegex(ValueError, "Invalid password-hash"):
            validate_password_hash("not-a-password-hash")

    def test_app_requires_login_before_showing_workspace(self):
        project_root = Path(__file__).resolve().parents[1]
        environment = {
            "MONGODB_URI": "",
            "DOCUMIND_AUTH_USERNAME": "owner",
            "DOCUMIND_AUTH_PASSWORD_HASH": self.password_hash,
        }
        with patch.dict(os.environ, environment):
            app = AppTest.from_file(str(project_root / "app.py")).run(timeout=15)
            self.assertFalse(app.exception)
            self.assertEqual(
                [widget.label for widget in app.text_input],
                ["Username", "Password"],
            )

            app.text_input[0].set_value("owner")
            app.text_input[1].set_value("wrong-password")
            app.button[0].click().run(timeout=15)
            self.assertFalse(app.exception)
            self.assertFalse(
                any(button.label == "Log out" for button in app.sidebar.button)
            )

            app.text_input[0].set_value("owner")
            app.text_input[1].set_value(self.password)
            app.button[0].click().run(timeout=15)

            self.assertFalse(app.exception)
            logout_button = next(
                button for button in app.sidebar.button if button.label == "Log out"
            )
            logout_button.click().run(timeout=15)
            self.assertFalse(app.exception)
            self.assertEqual(
                [widget.label for widget in app.text_input],
                ["Username", "Password"],
            )


if __name__ == "__main__":
    unittest.main()
