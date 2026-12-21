"""Containment and artifact-boundary regressions; no Docker, model or GPU work."""
import io
import hashlib
import json
from pathlib import Path
import tempfile
import tarfile
import unittest
from unittest.mock import patch
import subprocess

import build_public_release as release


class ReleaseBoundaryTests(unittest.TestCase):
    def test_low_memory_refuses_before_launch(self):
        with self.assertRaisesRegex(ValueError, 'no command started'):
            release.available_memory('MemAvailable: 10485760 kB\n')
        self.assertEqual(release.available_memory('MemAvailable: 11534336 kB\n'), 11 * 1024**3)

    def test_missing_available_estimate_fails_closed(self):
        with self.assertRaises(ValueError):
            release.available_memory('MemFree: 99999999 kB\n')

    def test_inside_mode_requires_exact_cgroup_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, value in [('memory.max', str(release.MEMORY)), ('memory.swap.max', '0'),
                                ('cpu.max', '150000 100000'), ('pids.max', str(release.PIDS))]:
                (root / name).write_text(value)
            release.validate_cgroup(root)
            for name, value in [('memory.max', 'max'), ('memory.swap.max', '4096'),
                                ('cpu.max', 'max 100000'), ('pids.max', 'max')]:
                original = (root / name).read_text()
                (root / name).write_text(value)
                with self.assertRaises(ValueError):
                    release.validate_cgroup(root)
                (root / name).write_text(original)

    def test_source_archive_rejects_links_and_traversal(self):
        for name, kind in [('../escape', tarfile.REGTYPE), ('/escape', tarfile.REGTYPE),
                           ('link', tarfile.SYMTYPE), ('hardlink', tarfile.LNKTYPE)]:
            with self.subTest(name=name), io.BytesIO() as buffer:
                with tarfile.open(fileobj=buffer, mode='w') as archive:
                    member = tarfile.TarInfo(name)
                    member.type = kind
                    archive.addfile(member)
                buffer.seek(0)
                with tarfile.open(fileobj=buffer) as archive, self.assertRaises(ValueError):
                    release.safe_archive_members(archive)

    def test_binary_path_and_abi_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / 'binary'
            binary.write_bytes(b'\x7fELFsynthetic')
            self.assertEqual(release.verify_binary(binary, 'GLIBC_2.17 GLIBC_2.31'), ['2.17', '2.31'])
            for versions in ['GLIBC_2.35', 'no version information']:
                with self.assertRaises(ValueError):
                    release.verify_binary(binary, versions)
            binary.write_bytes(b'\x7fELF/home/example/source')
            with self.assertRaises(ValueError):
                release.verify_binary(binary, 'GLIBC_2.31')

    def test_dynamic_dependencies_are_actual_loader_entries(self):
        dynamic = (' 0x0000000000000001 (NEEDED)  Shared library: [libm.so.6]\n'
                   ' 0x0000000000000001 (NEEDED)  Shared library: [libc.so.6]\n')
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / 'beholdd'
            binary.write_bytes(b'\x7fELF ggml type; llama.cpp reference')
            with patch.object(release.subprocess, 'check_output', return_value=dynamic) as readelf:
                self.assertEqual(release.linked_libraries(binary), ['libc.so.6', 'libm.so.6'])
                self.assertEqual(readelf.call_args.args[0], ['readelf', '--dynamic', '--wide', str(binary)])
                self.assertEqual(readelf.call_args.kwargs['env']['LC_ALL'], 'C')
            for entry in ['(NEEDED) Shared library: [libllama.so.0]',
                          '(NEEDED) Shared library: [libggml-cpu.so]',
                          '(NEEDED) Shared library: [/opt/custom/libm.so.6]',
                          '(NEEDED) missing filename', '(RPATH) Library rpath: [/opt/custom]',
                          '(RUNPATH) Library runpath: [$ORIGIN]', '(FILTER) [libllama.so]']:
                with self.subTest(entry=entry), patch.object(
                        release.subprocess, 'check_output', return_value=dynamic + ' 0x1 ' + entry):
                    with self.assertRaisesRegex(ValueError, 'unexpected'):
                        release.linked_libraries(binary)
            with patch.object(release.subprocess, 'check_output', return_value='no dynamic section'):
                with self.assertRaisesRegex(ValueError, 'evidence'):
                    release.linked_libraries(binary)

    def test_standalone_executable_has_no_worker_launch_imports(self):
        main = '   8: 0000000000000000     0 FUNC GLOBAL DEFAULT UND __libc_start_main@GLIBC_2.34 (2)\n'
        for name in ['fork', 'execve', 'execvp', 'posix_spawn', 'posix_spawnp', 'popen', 'system']:
            with self.subTest(name=name), patch.object(
                    release.subprocess, 'check_output', return_value=main + main.replace('__libc_start_main', name)):
                with self.assertRaisesRegex(ValueError, 'launch imports'):
                    release.verify_standalone_imports('binary')
        with patch.object(release.subprocess, 'check_output', return_value=main):
            release.verify_standalone_imports('binary')
        with patch.object(release.subprocess, 'check_output', return_value=''):
            with self.assertRaisesRegex(ValueError, 'evidence'):
                release.verify_standalone_imports('binary')

    def test_standalone_graph_rejects_workers_unified_through_another_crate(self):
        metadata = {'packages': [{'id': 'cli', 'name': 'beholdd-cli'},
                                 {'id': 'rt', 'name': 'beholdd-runtime'}],
                    'resolve': {'root': 'cli', 'nodes': [
                        {'id': 'cli', 'deps': [{'pkg': 'rt', 'dep_kinds': [{'kind': None}]}]},
                        {'id': 'rt', 'deps': [], 'features': ['managed-workers']}]}}
        with self.assertRaisesRegex(ValueError, 'managed workers'):
            release.release_packages(metadata)

    def test_release_graph_follows_renamed_transitive_build_and_normal_edges(self):
        def edge(kind):
            return {'pkg': 'bindings', 'name': 'renamed', 'dep_kinds': [{'kind': kind}]}
        dependency = {'id': 'bindings', 'name': 'llama-cpp-sys-2'}
        transitive = {'id': 'kernel', 'deps': [edge('dev')]}
        metadata = {'packages': [{'id': 'cli', 'name': 'beholdd-cli'},
                                 {'id': 'kernel', 'name': 'beholdd-kernel'}, dependency,
                                 {'id': 'unused', 'name': 'ggml'}],
                    'resolve': {'root': 'cli', 'nodes': [
                        {'id': 'cli', 'deps': [{'pkg': 'kernel', 'dep_kinds': [{'kind': None}]}]},
                        transitive, {'id': 'bindings', 'deps': []}]}}
        self.assertEqual([p['name'] for p, _ in release.release_packages(metadata)],
                         ['beholdd-cli', 'beholdd-kernel'])
        for kind in [None, 'build']:
            transitive['deps'] = [edge(kind)]
            for name, links in [('llama-cpp-sys-2', None), ('llama_cpp_2', None),
                                ('ggml-sys', None), ('renamed-sys', 'llama')]:
                dependency.update(name=name, links=links)
                with self.subTest(kind=kind, name=name), self.assertRaisesRegex(ValueError, 'inference'):
                    release.release_packages(metadata)

    def test_packaged_server_cannot_search_the_builders_path_or_home(self):
        def inspect(arguments, **options):
            env = options['env']
            self.assertTrue(Path(arguments[0]).is_absolute())
            self.assertEqual(env['HOME'], options['cwd'])
            self.assertEqual(env['BEHOLDD_HOME'], options['cwd'])
            search = Path(env['PATH'])
            self.assertEqual(search.parent, Path(options['cwd']))
            self.assertEqual(list(search.iterdir()), [])
            self.assertNotIn('LD_LIBRARY_PATH', env)
            raise RuntimeError('checked before starting any process')

        with patch.object(release.subprocess, 'Popen', side_effect=inspect), \
                patch.object(release.socket, 'socket') as probe:
            probe.return_value.__enter__.return_value.getsockname.return_value = ('127.0.0.1', 1234)
            with self.assertRaisesRegex(RuntimeError, 'checked before'):
                release.smoke(Path('beholdd'))

    def test_iq_notice_preserves_provenance_and_full_mit_terms(self):
        kernel = release.ROOT / 'crates/beholdd-kernel'
        header = (kernel / 'src/iquant_tables.rs').read_text().split('\n\n', 1)[0]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            metadata = {'packages': [{'id': 'kernel', 'manifest_path': str(kernel / 'Cargo.toml'),
                                      'source': None, 'name': 'beholdd-kernel',
                                      'version': '0.0.1', 'license': 'Apache-2.0'}],
                        'resolve': {'root': 'kernel', 'nodes': [
                            {'id': 'kernel', 'deps': [], 'features': []}]}}
            with patch.object(release, 'CONTAINER_SOURCE', release.ROOT):
                release.license_inventory(metadata, output)
            notices = json.loads((output / 'inventory.json').read_text())[0]['notices']
            record, = [notice for notice in notices if notice.get('license') == 'MIT']
            notice = output / record['file']
            self.assertEqual(record['sha256'], release.digest(notice))
            self.assertEqual(record['license'], 'MIT')
            self.assertEqual(notice.read_text(), ''.join(
                line.removeprefix('//').removeprefix(' ') + '\n' for line in header.splitlines()))
            self.assertIn('Copyright (c) 2023-2026 The ggml authors', notice.read_text())
            self.assertIn('ggml-org/llama.cpp/blob/b11223', notice.read_text())
            self.assertTrue(notice.read_text().endswith('SOFTWARE.\n'))
            source = Path(temporary) / 'fixture/src/iquant_tables.rs'
            source.parent.mkdir(parents=True)
            source.write_text(header.replace('MERCHANTABILITY', 'altered') + '\n\n')
            with self.assertRaisesRegex(ValueError, 'MIT license changed'):
                release.collect_iq_notice(source.parent.parent, output)

    def test_timeout_removes_only_its_bounded_container_without_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            builder = release.Builder(Path(temporary))
            builder.logs.mkdir()
            with patch.object(release, 'admission', return_value=11 * 1024**3), \
                    patch.object(release.subprocess, 'run', side_effect=[
                        subprocess.CompletedProcess([], 0),
                        subprocess.TimeoutExpired(['docker', 'start'], release.TIMEOUT),
                        subprocess.CompletedProcess([], 0),
                    ]) as run:
                with self.assertRaises(subprocess.TimeoutExpired):
                    builder.stage('fixture', ['run', 'fixture-command'])
            self.assertEqual(run.call_count, 3)
            create = run.call_args_list[0].args[0]
            for option, value in [('--memory', str(release.MEMORY)), ('--memory-swap', str(release.MEMORY)),
                                  ('--cpus', '1.5'), ('--pids-limit', str(release.PIDS)),
                                  ('--network', 'none'), ('--cap-drop', 'ALL')]:
                self.assertEqual(create[create.index(option) + 1], value)
            self.assertNotIn('--privileged', create)
            self.assertNotIn('--device', create)
            self.assertIn('TMPDIR=/work/tmp', create)
            for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
                self.assertIn(name + '=1', create)
            self.assertIn('noexec', create[create.index('--tmpfs') + 1])
            self.assertEqual(run.call_args_list[-1].args[0],
                             ['docker', 'rm', '--force', create[create.index('--name') + 1]])
            self.assertEqual(builder.stages, [])

    def test_termination_unwinds_container_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary:
            builder = release.Builder(Path(temporary))
            builder.logs.mkdir()
            with patch.object(release, 'admission', return_value=11 * 1024**3), \
                    patch.object(release.subprocess, 'run', side_effect=[
                        subprocess.CompletedProcess([], 0), SystemExit(143),
                        subprocess.CompletedProcess([], 0),
                    ]) as run, self.assertRaises(SystemExit):
                builder.stage('fixture', ['run', 'fixture-command'])
            self.assertEqual(run.call_args_list[-1].args[0][:3], ['docker', 'rm', '--force'])
            self.assertEqual(run.call_count, 3)

    def test_license_source_cannot_escape_the_build_roots(self):
        metadata = {'packages': [{'id': 'untrusted', 'manifest_path': '/unreviewed/Cargo.toml'}],
                    'resolve': {'root': 'untrusted', 'nodes': [{'id': 'untrusted', 'deps': []}]}}
        with tempfile.TemporaryDirectory() as temporary, self.assertRaisesRegex(ValueError, 'outside'):
            release.license_inventory(metadata, Path(temporary))

    def test_rust_notice_uses_exact_scoped_distribution_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            notices = root / 'sysroot/share/doc/rust'
            notices.mkdir(parents=True)
            (notices / 'COPYRIGHT-library.html').write_text('synthetic standard library notice')
            (notices / 'COPYRIGHT.html').write_text('broader synthetic notice')
            result = release.collect_rust_notices(root / 'sysroot', root / 'output', 'synthetic rustc identity')
            self.assertEqual(result['scope'], 'standard-library')
            self.assertEqual([record['file'] for record in result['files']], ['COPYRIGHT-library.html'])
            self.assertEqual(result['files'][0]['sha256'], release.digest(notices / 'COPYRIGHT-library.html'))

    def test_rust_notice_absence_fails_and_broader_fallback_is_labeled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            notices = root / 'sysroot/share/doc/rust'
            notices.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, 'no standard-library'):
                release.collect_rust_notices(root / 'sysroot', root / 'missing', 'synthetic rustc')
            (notices / 'COPYRIGHT.html').write_text('synthetic full distribution notice')
            result = release.collect_rust_notices(root / 'sysroot', root / 'output', 'synthetic rustc')
            self.assertEqual(result['scope'], 'full-distribution')
            self.assertEqual([record['file'] for record in result['files']], ['COPYRIGHT.html'])

    def test_python_wheel_fetch_is_bound_to_exact_bytes(self):
        good = b'synthetic wheel payload'
        pin = {'filename': 'fixture.whl', 'url': 'https://files.pythonhosted.org/packages/fixture.whl',
               'sha256': hashlib.sha256(good).hexdigest(), 'bytes': len(good)}
        for payload, expected in [(good, True), (good[:-1], False), (good + b'x', False),
                                  (b'x' * len(good), False)]:
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as temporary:
                target = Path(temporary) / 'wheels'
                with patch.object(release.urllib.request, 'urlopen', return_value=io.BytesIO(payload)):
                    if expected:
                        release.download_python_wheel(pin, target)
                        self.assertEqual((target / 'fixture.whl').read_bytes(), good)
                    else:
                        with self.assertRaises(ValueError):
                            release.download_python_wheel(pin, target)
                        self.assertEqual(list(target.iterdir()), [])

    def test_hag_upstream_notices_are_complete_and_snapshot_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            inventory = {}
            for name in (*release.HAG_UPSTREAM_SOURCES, 'thirdparty.md'):
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('synthetic upstream notice for ' + name)
                inventory[name] = {'sha256': release.digest(path), 'bytes': path.stat().st_size}
            provenance = {'source': {'repository': 'https://github.com/exec-software/exec-hag',
                          'revision': 'a' * 40, 'dirty': False}, 'files': inventory}
            (source / 'provenance.json').write_text(json.dumps(provenance))
            release.collect_hag_upstream(source, root / 'output')
            for name in (*inventory, 'provenance.json'):
                self.assertEqual((root / 'output' / name).read_bytes(), (source / name).read_bytes())
            omitted = source / release.HAG_UPSTREAM_SOURCES[0]
            original = omitted.read_bytes()
            omitted.unlink()
            with self.assertRaisesRegex(ValueError, 'absent or differs'):
                release.collect_hag_upstream(source, root / 'missing')
            omitted.write_bytes(original + b' altered')
            with self.assertRaisesRegex(ValueError, 'absent or differs'):
                release.collect_hag_upstream(source, root / 'altered')


if __name__ == '__main__':
    unittest.main()
