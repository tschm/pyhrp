<!-- Copyright (c) 2025 Jebel Quant Research -->
<!-- SPDX-License-Identifier: MIT -->

# Contributing

This document is a guide to contributing to the project.

We welcome all contributions. You don't need to be an expert to help out.

## Checklist

Contributions are made through
[pull requests](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests).
Before sending a pull request, make sure you do the following:

- Run `make fmt` to make sure your code follows our [coding style](#code-style).
- Run `make test` to make sure that all tests pass.
- [Write unit tests](#writing-unit-tests) for new functionality.

If setup or tooling fails, run `make doctor`. It checks the prerequisites and says how to
install what is missing.

## Building from source

Clone this project's repository, go to its root and install the dependencies:

```bash
make install
```

`make help` lists everything else you can run.

### Windows

The `Makefile` needs GNU Make and a POSIX shell. On Windows, use the Windows Subsystem for
Linux (WSL):

1. Install WSL with an Ubuntu distribution (PowerShell, as administrator):

   ```bash
   wsl --install -d Ubuntu
   ```

2. Inside the Ubuntu shell, install the basic tools:

   ```bash
   sudo apt-get update && sudo apt-get install -y make git curl
   ```

3. Clone the project **inside the WSL filesystem** (e.g. under `~/projects`), not under
   `/mnt/c/...`. Access across the two filesystems is much slower and can break file
   permissions.

4. Run `make doctor`, then `make install`, in the project's root.

## Contributing code

Once you've made your pull request, a member of the development team will review it. You
might have a few back-and-forths with your reviewer before it is accepted, which is
completely normal.

Your pull request starts the continuous integration checks. If any of them fail, please fix
your code and push another commit, which runs them again.

If you'd like to add a new feature, please propose it in an issue first, to make sure that
your priorities align with ours.

If you'd like to contribute code but don't know where to start, try one of the following:

- Read the source and improve the documentation, or address TODOs.
- Browse the open issues and look for the ones tagged "help wanted".

## Commit conventions

We use [Conventional Commits](https://www.conventionalcommits.org/). Every commit message must have a
structured prefix so tooling can generate changelogs automatically.

### Format

```
<type>(<scope>): <short summary>
```

`scope` is optional but encouraged when the change is limited to a specific area.

### Types

| Type       | When to use                                      |
|------------|--------------------------------------------------|
| `feat`     | New feature or capability                        |
| `fix`      | Bug fix                                          |
| `docs`     | Documentation only                               |
| `refactor` | Code change that is neither a fix nor a feature  |
| `test`     | Adding or updating tests                         |
| `ci`       | CI / build system changes                        |
| `chore`    | Maintenance tasks (deps, tooling, config)        |
| `perf`     | Performance improvement                          |
| `security` | Security fix or hardening                        |

### Examples

```
feat(export): add a CSV format
fix: resolve relative paths in the config file
docs: explain the commit conventions
ci: cache dependencies between runs
```

### Breaking changes

Append `!` after the type/scope and add a `BREAKING CHANGE:` footer:

```
feat!: rename the `output` option to `target`

BREAKING CHANGE: the `output` option no longer exists; use `target`.
```

## Code style

`make fmt` runs the project's formatters and linters. Run it before sending a pull request,
and fix any errors it reports:

```bash
make fmt
```

## Writing unit tests

Most code changes need new unit tests. Bug fixes need them too, since a bug usually means
that a test was missing. When adding tests, look for an existing file they belong in. For a
new feature, you might want to create a new one.

## Running unit tests

To run all unit tests:

```bash
make test
```

Please make sure that your change doesn't cause any of them to fail.
