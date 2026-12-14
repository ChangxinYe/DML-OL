import subprocess
import unittest
from unittest.mock import patch

from scripts import release_checkpoints as release


class DraftTest(unittest.TestCase):
    def setUp(self):
        self.name = "baselines-cub-margin.pt"
        self.local = {self.name: ("model.pt", {"bytes": 5, "sha256": "abc"})}
        self.remote = {"name": self.name, "size": 5, "digest": "sha256:abc",
                       "state": "uploaded"}
        self.draft = {"id": 7, "draft": True, "name": release.TITLE,
                      "tag_name": release.TAG, "assets": []}
        self.api = self.enterContext(patch.object(release, "api"))

    def test_create_draft_only(self):
        self.api.side_effect = [[[]], self.draft]
        self.assertEqual(release.find_or_create_draft(), 7)
        self.assertIs(self.api.call_args.kwargs["body"]["draft"], True)

    def test_published_or_unrelated_release_is_untouched(self):
        for change in ({"draft": False}, {"name": "Another draft"}):
            self.api.reset_mock()
            self.api.return_value = [[self.draft | change]]
            with self.assertRaises(ValueError):
                release.upload_draft(self.local)
            self.assertEqual(self.api.call_count, 1)

    def test_never_overwrite_unverified_assets(self):
        for change in ({"digest": None}, {"digest": "sha256:wrong"},
                       {"size": 6}, {"state": "starter"}, {"name": "other.pt"}):
            self.api.side_effect = [[[self.draft]], self.draft | {"assets": [self.remote | change]}]
            with self.assertRaises(ValueError):
                release.upload_draft(self.local)

    @patch("time.sleep")
    def test_connection_lost_after_server_received_file(self, sleep):
        complete = self.draft | {"assets": [self.remote]}
        self.api.side_effect = [[[self.draft]], self.draft,
                                subprocess.TimeoutExpired("gh", 900), complete, complete]
        release.upload_draft(self.local)
        uploads = [c for c in self.api.call_args_list if "POST" in c.args]
        self.assertEqual(len(uploads), 1)
        self.assertEqual(uploads[0].args[0],
                         f"https://uploads.github.com/{release.RELEASES}/7/assets?name={self.name}")
        sleep.assert_called_once()

    def test_incomplete_final_listing_is_not_success(self):
        self.api.side_effect = [[[self.draft]], self.draft, self.remote, self.draft]
        with self.assertRaisesRegex(ValueError, "Incomplete draft"):
            release.upload_draft(self.local)


if __name__ == "__main__":
    unittest.main()
