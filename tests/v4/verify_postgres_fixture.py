"""Fail closed on mismatched disposable fixture layouts and verify the actual ngx DB."""
import json
import os
import re
import subprocess
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_layout(config, major, project):
    require(major in {"16", "18"}, "unsupported fixture PostgreSQL major")
    require(re.fullmatch(rf"paperless-ci-pg{major}-[0-9]+-[0-9]+-[0-9]+", project)
            or project == ("paperless-ai-v4-pg18-e2e" if major == "18" else "paperless-ai-v4-e2e"),
            "unexpected fixture project")
    require(config.get("name") == project, "resolved project differs")
    services = config["services"]
    require(set(services) == {"db", "redis", "paperless", "mock-ai", "init", "ai", "runner"},
            "unexpected fixture services")
    if major == "18":
        require(all(services[s].get("image") == f"paperless-ai-v4-pg18-e2e:{project}"
                    for s in ("init", "ai", "runner")), "PG18 app image is not isolated")
    db = services["db"]
    require(re.fullmatch(rf"postgres:{major}\.[0-9]+-alpine", db["image"]),
            "unexpected PostgreSQL image")
    allowed_volumes = {"database", "documents", "paperless-data", "ai-data", "fixture-state"}
    if major == "18":
        allowed_volumes.add("database18")
    require(set(config["volumes"]) <= allowed_volumes, "unexpected named volumes")
    for source, v in config["volumes"].items():
        require(not v.get("external") and v.get("name") == f"{project}_{source}",
                "non-project-owned named volume")
        require(not v.get("driver_opts"), "unexpected volume driver options")
    expected = {
        "db": ("database18" if major == "18" else "database",
               "/var/lib/postgresql" if major == "18" else "/var/lib/postgresql/data"),
    }
    for service, volumes in {
        "db": [expected["db"]],
        "paperless": [("documents", "/usr/src/paperless/media"),
                      ("paperless-data", "/usr/src/paperless/data")],
        "init": [("ai-data", "/app/data"), ("fixture-state", "/fixtures")],
        "ai": [("ai-data", "/app/data")],
        "runner": [("ai-data", "/app/data"), ("fixture-state", "/fixtures")],
    }.items():
        mounts = services[service]["volumes"]
        actual = {(m.get("source"), m.get("target")) for m in mounts if m.get("type") == "volume"}
        require(actual == set(volumes), f"mismatched {service} fixture volume set")
        for source, target in volumes:
            require(sum(m.get("target") == target for m in mounts) == 1,
                    f"duplicate {service} mount target")
            v = config["volumes"][source]
            require(not v.get("external") and v.get("name") == f"{project}_{source}",
                    "non-project-owned named volume")
            require(not v.get("driver_opts"), "unexpected volume driver options")
        if service == "db":
            require(len(mounts) == 1, "unexpected database mount")
    require(set(config["networks"]) == {"fixture"}, "unexpected top-level network")
    require(config["networks"]["fixture"].get("internal") is True
            and not config["networks"]["fixture"].get("external")
            and not config["networks"]["fixture"].get("driver_opts")
            and config["networks"]["fixture"].get("name") == f"{project}_fixture",
            "non-isolated fixture network")
    require(all(set(s.get("networks", {})) == {"fixture"} for s in services.values()),
            "unexpected service network")
    for key, value in {"PAPERLESS_DBENGINE": "postgresql", "PAPERLESS_DBHOST": "db",
                       "PAPERLESS_DBNAME": "paperless_test", "PAPERLESS_DBUSER": "test"}.items():
        require(services["paperless"]["environment"].get(key) == value, "unexpected ngx database configuration")


def compose(*args):
    return subprocess.check_output(["docker", "compose", *args], text=True, stderr=subprocess.PIPE)


def verify_live(major, image):
    db = compose("exec", "-T", "db", "psql", "-U", "test", "-d", "paperless_test",
                 "-Atc", "SHOW server_version_num").strip()
    minor = int(re.fullmatch(rf"postgres:{major}\.([0-9]+)-alpine", image).group(1))
    require(db == str(int(major) * 10000 + minor), "unexpected actual server version")
    code = (
        "from django.db import connection; "
        "assert connection.vendor == 'postgresql'; "
        "assert connection.settings_dict['HOST'] == 'db'; "
        "c = connection.cursor(); "
        "c.execute('SELECT current_database()'); "
        "assert c.fetchone()[0] == 'paperless_test'; "
        "c.execute('SHOW server_version_num'); "
        "print('NGX_POSTGRES_VERSION=' + c.fetchone()[0])"
    )
    ngx = compose("exec", "-T", "paperless", "python3",
                  "/usr/src/paperless/src/manage.py", "shell", "-c", code)
    require([line.partition("=")[2] for line in ngx.splitlines()
             if line.startswith("NGX_POSTGRES_VERSION=")] == [db],
            "actual ngx connection differs from the fixture database")
    print(f"PASS: actual ngx connection and database container agree on PostgreSQL {db}")


if __name__ == "__main__":
    try:
        major = os.environ["EXPECTED_POSTGRES_MAJOR"]
        project = os.environ["COMPOSE_PROJECT_NAME"]
        if sys.argv[1:] == ["--live"]:
            config = json.loads(compose("config", "--format", "json"))
            verify_layout(config, major, project)
            verify_live(major, config["services"]["db"]["image"])
        elif not sys.argv[1:]:
            verify_layout(json.load(sys.stdin), major, project)
            print("PASS: synthetic database/media/Learning volumes and network have isolated project names")
        else:
            raise ValueError("unexpected argument")
    except (ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        # Never emit resolved configuration, subprocess output, or credentials.
        print("Fixture verification failed: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
