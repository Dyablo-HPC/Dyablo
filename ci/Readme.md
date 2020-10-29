# Dyablo ci

These scripts are meant to be used for gitlab-ci

## Gitlab runner docker configuration

To build and run openmp test cases, runner must have tag `docker`

For CUDA testcases , runner must have tag 'docker-cuda' and be configured to support GPUs :
* nvidia-docker2 must be installed
* config.toml must be configured to use GPUs over docker
```
[[runners]]
  url = "https://gitlab.maisondelasimulation.fr/"
  executor = "docker"
  [...]
  [runners.docker]
    runtime = "nvidia"
    [...]
```