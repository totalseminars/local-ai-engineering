# CI workflow

`ci.yml` is the CI/CD workflow from the Testing AI Systems section of the
course. The videos show it at `.github/workflows/ci.yml`. It is kept here
instead so that it does not run in this course repository.

To use it, copy it to the same place in your own repository:

```bash
mkdir -p .github/workflows
cp ci/ci.yml .github/workflows/ci.yml
```

If you attach a self-hosted runner, use a private repository: on a public
one, pull requests from forks can run code on your machine.
