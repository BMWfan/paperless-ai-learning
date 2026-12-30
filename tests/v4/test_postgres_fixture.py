import copy
import unittest
from unittest.mock import patch

from verify_postgres_fixture import verify_layout, verify_live


def fixture(major):
    project = f"paperless-ci-pg{major}-101-1-0"
    database = "database18" if major == "18" else "database"
    target = "/var/lib/postgresql" if major == "18" else "/var/lib/postgresql/data"
    pairs = {
        "db": [(database, target)],
        "paperless": [("documents", "/usr/src/paperless/media"), ("paperless-data", "/usr/src/paperless/data")],
        "init": [("ai-data", "/app/data"), ("fixture-state", "/fixtures")],
        "ai": [("ai-data", "/app/data")],
        "runner": [("ai-data", "/app/data"), ("fixture-state", "/fixtures")],
    }
    config = {"name": project, "services": {}, "volumes": {},
              "networks": {"fixture": {"internal": True, "name": f"{project}_fixture"}}}
    for service, volumes in pairs.items():
        config["services"][service] = {"networks": {"fixture": {}}, "volumes": [
            {"type": "volume", "source": name, "target": mount} for name, mount in volumes]}
        for name, _ in volumes:
            config["volumes"][name] = {"name": f"{project}_{name}"}
    for name in ("redis", "mock-ai"):
        config["services"][name] = {"networks": {"fixture": {}}}
    if major == "18":
        for name in ("init", "ai", "runner"):
            config["services"][name]["image"] = f"paperless-ai-v4-pg18-e2e:{project}"
    config["services"]["db"]["image"] = f"postgres:{major}.6-alpine"
    config["services"]["paperless"]["environment"] = {
        "PAPERLESS_DBENGINE": "postgresql", "PAPERLESS_DBHOST": "db",
        "PAPERLESS_DBNAME": "paperless_test", "PAPERLESS_DBUSER": "test"}
    return config, project


class FixtureIsolationTests(unittest.TestCase):
    def test_both_fresh_layouts(self):
        for major in ("16", "18"):
            config, project = fixture(major)
            verify_layout(config, major, project)

    def test_reject_cross_major_project_and_mount(self):
        config, project = fixture("18")
        with self.assertRaises(ValueError):
            verify_layout(config, "18", "paperless-ai-v4-e2e")
        config["services"]["db"]["volumes"][0]["target"] += "/data"
        with self.assertRaises(ValueError):
            verify_layout(config, "18", project)

    def test_reject_foreign_external_or_mismatched_volumes(self):
        config, project = fixture("18")
        for name in ("database18", "documents", "paperless-data", "ai-data", "fixture-state"):
            bad = copy.deepcopy(config)
            bad["volumes"][name]["name"] = "paperless-ai-v4-e2e_" + name
            with self.assertRaises(ValueError):
                verify_layout(bad, "18", project)
            bad = copy.deepcopy(config)
            bad["volumes"][name]["external"] = True
            with self.assertRaises(ValueError):
                verify_layout(bad, "18", project)

    def test_reject_wrong_image_or_connection(self):
        config, project = fixture("18")
        bad = copy.deepcopy(config)
        bad["services"]["db"]["image"] = "postgres:19.1-alpine"
        with self.assertRaises(ValueError):
            verify_layout(bad, "18", project)
        config["services"]["paperless"]["environment"]["PAPERLESS_DBHOST"] = "unrelated"
        with self.assertRaises(ValueError):
            verify_layout(config, "18", project)

    def test_live_version_through_native_connection(self):
        with patch("verify_postgres_fixture.compose", side_effect=["180006\n", "NGX_POSTGRES_VERSION=180006\n"]) as mock:
            verify_live("18", "postgres:18.6-alpine")
            self.assertEqual(mock.call_count, 2)
            self.assertIn("/usr/src/paperless/src/manage.py", mock.call_args.args)
        with patch("verify_postgres_fixture.compose", side_effect=["180006\n", "NGX_POSTGRES_VERSION=160006\n"]):
            with self.assertRaises(ValueError):
                verify_live("18", "postgres:18.6-alpine")
        with patch("verify_postgres_fixture.compose", return_value="180005\n"):
            with self.assertRaises(ValueError):
                verify_live("18", "postgres:18.6-alpine")

    def test_unused_inherited_volume_and_network_must_be_owned(self):
        config, project = fixture("18")
        config["volumes"]["database"] = {"name": project + "_database"}
        verify_layout(config, "18", project)
        config["volumes"]["database"]["name"] = "paperless-ai-v4-e2e_database"
        with self.assertRaises(ValueError):
            verify_layout(config, "18", project)
        config["volumes"]["database"]["name"] = project + "_database"
        config["networks"]["unused"] = {"name": "paperless-ai-v4-e2e_fixture"}
        with self.assertRaises(ValueError):
            verify_layout(config, "18", project)

    def test_reject_shared_pg16_app_image(self):
        config, project = fixture("18")
        config["services"]["ai"]["image"] = "paperless-ai-v4-e2e:local"
        with self.assertRaises(ValueError):
            verify_layout(config, "18", project)

    def test_reject_external_network(self):
        config, project = fixture("18")
        config["networks"]["fixture"]["internal"] = False
        with self.assertRaises(ValueError):
            verify_layout(config, "18", project)


if __name__ == "__main__":
    unittest.main()
