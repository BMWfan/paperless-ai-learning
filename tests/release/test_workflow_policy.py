"""Offline trigger/privilege contracts; no GitHub or registry writes."""
import pathlib
import unittest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
# BaseLoader deliberately preserves the YAML key `on` instead of YAML 1.1 booleans.
def workflow(name):
    return yaml.load((ROOT / '.github/workflows' / name).read_text(), Loader=yaml.BaseLoader)

# Only immutable refs with separately reviewed action identity/runtime qualify.
REVIEWED_ACTION_MAJORS = {
    ('actions/github-script', '3a2844b7e9c422d3c10d287c895573f7108da1b3'): 9,  # v9.0.0
}

def action_major(action, ref):
    if ref.startswith('v'):
        return int(ref[1:].split('.')[0])
    if (action, ref) in REVIEWED_ACTION_MAJORS:
        return REVIEWED_ACTION_MAJORS[(action, ref)]
    raise ValueError(f'Unreviewed action ref: {action}@{ref}')

class WorkflowPolicy(unittest.TestCase):
    def test_validation_action_runtimes_and_app_version(self):
        # Node20 action majors cause warnings even when app tests use Node22.
        minimum = {'actions/checkout': 7, 'actions/setup-node': 7,
                   'actions/setup-python': 6, 'actions/upload-artifact': 7,
                   'actions/download-artifact': 8, 'actions/github-script': 8,
                   'docker/setup-buildx-action': 4, 'docker/setup-qemu-action': 4,
                   'docker/login-action': 4, 'docker/build-push-action': 7}
        for path in (ROOT / '.github/workflows').glob('*.yml'):
            if path.name == 'stale.yml':  # Separate SPEC39 / PR40.
                continue
            doc = workflow(path.name)
            for job in doc.get('jobs', {}).values():
                for step in job.get('steps', []):
                    action, _, ref = step.get('uses', '').partition('@')
                    if action in minimum:
                        self.assertGreaterEqual(action_major(action, ref), minimum[action], (path.name, action, ref))
                    if action == 'actions/setup-node':
                        self.assertEqual(str(step['with']['node-version']).split('.')[0], '22')
                    if action == 'actions/upload-artifact':
                        self.assertNotEqual(step.get('with', {}).get('archive'), 'false')
                    if action == 'actions/download-artifact':
                        self.assertNotIn(step.get('with', {}).get('digest-mismatch', 'error'), ['ignore', 'warn', 'info'])

    def test_reviewed_github_script_pin_is_exact_and_unknown_shas_fail(self):
        pin = '3a2844b7e9c422d3c10d287c895573f7108da1b3'
        self.assertEqual(action_major('actions/github-script', pin), 9)
        self.assertEqual(action_major('actions/checkout', 'v7.0.1'), 7)
        with self.assertRaises(ValueError):
            action_major('actions/github-script', '0' * 40)
        with self.assertRaises(ValueError):
            action_major('actions/checkout', pin)
        doc = workflow('manualPush.yml')
        refs = [step['uses'] for job in doc['jobs'].values() for step in job.get('steps', [])
                if step.get('uses', '').startswith('actions/github-script@')]
        self.assertEqual(refs, [f'actions/github-script@{pin}'] * 2)

    def test_node_fixture_major_and_dependency_update_scope(self):
        dockerfile = (ROOT / 'Dockerfile').read_text()
        self.assertIn('FROM node:22-bookworm-slim AS build', dockerfile)
        self.assertIn('FROM node:22-bookworm-slim AS runtime-cpu', dockerfile)
        self.assertIn('COPY --from=node:22-bookworm-slim /usr/local/bin/node', dockerfile)
        compose = yaml.load((ROOT / 'docker-compose.test.yml').read_text(), Loader=yaml.BaseLoader)
        self.assertRegex(compose['services']['mock-ai']['image'], r'^node:22(?:[.-]|$)')
        self.assertRegex(compose['services']['db']['image'], r'^postgres:16(?:[.-]|$)')
        self.assertEqual(compose['services']['paperless']['environment']['PAPERLESS_DBENGINE'], 'postgresql')
        dep = yaml.load((ROOT / '.github/dependabot.yml').read_text(), Loader=yaml.BaseLoader)
        scopes = {(u['package-ecosystem'], u['directory']): u for u in dep['updates']}
        for key in [('docker', '/'), ('docker-compose', '/')]:
            node = next(i for i in scopes[key]['ignore'] if i['dependency-name'] == 'node')
            self.assertEqual(node['update-types'], ['version-update:semver-major'])
            self.assertNotIn('versions', node)
        for key in [('docker', '/'), ('docker', '/tests/e2e'), ('docker-compose', '/')]:
            for ignore in scopes[key].get('ignore', []):
                self.assertNotIn('versions', ignore)
        self.assertIn(('npm', '/'), scopes)
        self.assertIn(('github-actions', '/'), scopes)

    def test_stale_remains_opt_in_issue_only(self):
        doc = workflow('stale.yml')
        self.assertEqual(set(doc['on']), {'schedule'})
        self.assertEqual(doc['permissions'], {'contents': 'read', 'issues': 'write'})
        step, = doc['jobs']['stale']['steps']
        self.assertRegex(step['uses'], r'^actions/stale@[0-9a-f]{40}$')
        options = step['with']
        self.assertEqual(options['only-issue-labels'], 'stale-opt-in')
        self.assertEqual(set(options['exempt-issue-labels'].split(',')), {'wontfix', 'bug'})
        self.assertEqual(options['days-before-issue-stale'], '7')
        self.assertEqual(options['days-before-issue-close'], '3')
        self.assertEqual(options['days-before-pr-stale'], '-1')
        self.assertEqual(options['days-before-pr-close'], '-1')
        self.assertEqual(options['remove-pr-stale-when-updated'], 'false')
        self.assertEqual(options['repo-token'], '${{ github.token }}')
        self.assertNotEqual(options.get('delete-branch'), 'true')

    def test_automatic_build_cannot_publish(self):
        doc = workflow('docker-build-push.yml')
        self.assertEqual(set(doc['on']), {'pull_request', 'push'})
        self.assertEqual(doc['permissions'], {'contents': 'read'})
        steps = doc['jobs']['build']['steps']
        self.assertFalse(any('login-action' in s.get('uses', '') for s in steps))
        builds = [s for s in steps if 'build-push-action' in s.get('uses', '')]
        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0]['with']['push'], 'false')

    def test_only_manual_path_has_write_access_and_environment(self):
        doc = workflow('manualPush.yml')
        self.assertEqual(set(doc['on']), {'workflow_dispatch'})
        self.assertEqual(doc['on']['workflow_dispatch']['inputs']['latest']['default'], 'false')
        self.assertNotIn('default', doc['on']['workflow_dispatch']['inputs']['tag'])
        self.assertEqual(doc['jobs']['preflight']['permissions'], {'contents': 'read', 'actions': 'read'})
        job = doc['jobs']['publish']
        self.assertEqual(job['needs'], 'preflight')
        self.assertEqual(job['environment'], 'ghcr-release')
        self.assertEqual(job['permissions']['packages'], 'write')
        steps = job['steps']
        gate = next(i for i,s in enumerate(steps) if 'registry-tags' in s.get('with', {}).get('script', ''))
        login = next(i for i,s in enumerate(steps) if 'login-action' in s.get('uses', ''))
        build = next(i for i,s in enumerate(steps) if 'build-push-action' in s.get('uses', ''))
        self.assertLess(gate, login)
        self.assertLess(login, build)
        self.assertEqual(steps[login]['with']['registry'], 'ghcr.io')
        self.assertEqual(steps[build]['with']['push'], 'true')
        self.assertTrue(any(s.get('with', {}).get('ref') == '${{ needs.preflight.outputs.sha }}' for s in steps[gate+1:login]))

    def test_build_embeds_only_verified_release_identity(self):
        manual = workflow('manualPush.yml')
        publish = manual['jobs']['publish']
        build = next(s for s in publish['steps'] if 'build-push-action' in s.get('uses', ''))
        self.assertEqual(build['with']['build-args'].strip(),
                         'PAPERLESS_AI_RELEASE_VERSION=${{ needs.preflight.outputs.tag }}')
        validation = workflow('docker-build-push.yml')
        check = next(s for s in validation['jobs']['build']['steps'] if 'build-push-action' in s.get('uses', ''))
        self.assertNotIn('PAPERLESS_AI_RELEASE_VERSION', check['with'].get('build-args', ''))
        dockerfile = (ROOT / 'Dockerfile').read_text()
        runtime = dockerfile.split('FROM runtime-${VARIANT}', 1)[1]
        self.assertIn('ARG PAPERLESS_AI_RELEASE_VERSION=""', runtime)
        self.assertIn('PAPERLESS_AI_RELEASE_VERSION=${PAPERLESS_AI_RELEASE_VERSION}', runtime)
        self.assertIn('org.opencontainers.image.version="${PAPERLESS_AI_RELEASE_VERSION}"', runtime)
        self.assertIn('org.opencontainers.image.source="https://github.com/BMWfan/paperless-ai-learning"', runtime)

    def test_rename_preserves_package_and_repository_gates(self):
        manual = workflow('manualPush.yml')
        model = workflow('model-regression.yml')
        identity = "github.repository_owner == 'BMWfan' && github.repository_id == '1356851836'"
        self.assertEqual(manual['jobs']['preflight']['if'],
                         identity + " && github.ref == 'refs/heads/main'")
        self.assertEqual(model['jobs']['measure']['if'],
                         identity + ' && github.run_attempt == 1 && github.sha == inputs.reviewed_sha')
        publish = manual['jobs']['publish']
        self.assertEqual(publish['needs'], 'preflight')
        gate = next(s['with']['script'] for s in publish['steps']
                    if 'registry-tags' in s.get('with', {}).get('script', ''))
        self.assertIn("const image = 'bmwfan/paperless-ai';", gate)
        self.assertIn("requireAbsent(image,", gate)
        self.assertIn("core.exportVariable('RELEASE_IMAGE', `ghcr.io/${image}`);", gate)
        self.assertNotIn('context.repo.repo', gate)

    def test_model_measurement_is_manual_and_secret_is_step_scoped(self):
        doc = workflow('model-regression.yml')
        self.assertEqual(set(doc['on']), {'workflow_dispatch'})
        self.assertEqual(doc['permissions'], {'contents': 'read'})
        job = doc['jobs']['measure']
        self.assertEqual(job['environment'], 'model-regression')
        self.assertIn('github.sha == inputs.reviewed_sha', job['if'])
        steps = job['steps']
        self.assertEqual(steps[1]['with']['ref'], '${{ github.sha }}')
        self.assertEqual(steps[1]['with']['persist-credentials'], 'false')
        secret_steps = [step for step in steps if 'secrets.' in str(step)]
        self.assertEqual(len(secret_steps), 1)
        self.assertEqual(secret_steps[0]['run'], 'node --import tsx test/helpers/runModelRegression.ts')

    def test_gpt41_confirmation_keeps_protection_and_read_only_archiving(self):
        doc = workflow('model-regression.yml')
        self.assertIn('amount-scope-confirmation-gpt41', doc['on']['workflow_dispatch']['inputs']['mode']['options'])
        job = doc['jobs']['measure']
        self.assertIn('github.run_attempt == 1', job['if'])
        self.assertIn('MODEL_REGRESSION_APPROVED_SHA', str(job['steps'][0]))
        uploads = [s for s in job['steps'] if 'upload-artifact' in s.get('uses', '')]
        self.assertTrue(all(s['with']['retention-days'] == '90' for s in uploads))
        audit = next(s for s in job['steps'] if 'audit-amount-report.mjs' in s.get('run', ''))
        self.assertIn('always()', audit['if'])
        self.assertIn('--gpt41', audit['run'])
        self.assertNotIn('secrets.', str(audit))

    def test_live_currency_v2_keeps_manual_gate_and_source_preservation(self):
        doc = workflow('model-regression.yml')
        self.assertIn('currency-stages-v2', doc['on']['workflow_dispatch']['inputs']['mode']['options'])
        self.assertEqual(doc['permissions'], {'contents': 'read'})
        job = doc['jobs']['measure']
        self.assertEqual(job['environment'], 'model-regression')
        self.assertIn('github.run_attempt == 1', job['if'])
        steps = job['steps']
        source = next(s for s in steps if s.get('with', {}).get('path') == 'model-regression-report.json')
        audit = next(s for s in steps if 'audit-currency-live.mjs' in s.get('run', ''))
        self.assertLess(steps.index(source), steps.index(audit))
        self.assertEqual(source['if'], 'always()')
        self.assertIn('always()', audit['if'])
        self.assertIn("inputs.mode == 'currency-stages-v2'", audit['if'])
        self.assertIn('--emit-source', audit['run'])
        self.assertNotIn('secrets.', str(audit))
        self.assertTrue(any('currency-live-cli.test.ts' in s.get('run', '') for s in steps))
        self.assertEqual(sum('secrets.' in str(s) for s in steps), 1)

    def test_discord_removed_and_main_is_actually_tested(self):
        self.assertFalse((ROOT / '.github/workflows/release-to-discord.yml').exists())
        self.assertIn('main', workflow('learning-e2e.yml')['on']['push']['branches'])
        self.assertEqual(workflow('learning-e2e.yml')['permissions'], {'contents': 'read'})
        for path in (ROOT / '.github/workflows').glob('*.yml'):
            text = path.read_text()
            self.assertNotIn('DISCORD_WEBHOOK', text)
            self.assertNotIn('DOCKER_PASSWORD', text)
            if path.name != 'manualPush.yml':
                self.assertNotIn('push: true', text)
                self.assertNotIn('packages: write', text)

if __name__ == '__main__':
    unittest.main()
