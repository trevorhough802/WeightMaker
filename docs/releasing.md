# Publishing an update

Every copy of WeightMaker that is running (or starts later) picks up a new GitHub release and offers to install it.

## Steps

1. Merge your changes into `main`.
2. Publish a release with a higher version tag, in either of these ways:
   * **On GitHub**: Releases → *Draft a new release* → *Choose a tag* → type a new tag such as `v0.2.0` (target `main`) → add notes → **Publish release**.
   * **From a terminal**:
     ```
     git checkout main && git pull
     git tag v0.2.0
     git push origin v0.2.0
     ```
3. The **Release** workflow (`.github/workflows/release.yml`) runs the tests, builds `WeightMaker-0.2.0.zip` with `weightmaker/version.py` set to `0.2.0`, and attaches it with a `.sha256` checksum to the release (creating the release if you pushed only a tag). It takes a few minutes; watch it under the repository's **Actions** tab.

You don't need to edit `weightmaker/version.py` by hand: the tag is the version. Keep it in step anyway if you like, so a copy run straight from the source shows the right number.

## Rules the updater follows

* Tags must look like `vMAJOR.MINOR.PATCH` (e.g. `v1.4.2`) and be higher than the installed version to be offered.
* Drafts and releases marked **pre-release** are never offered, so you can use them for testing.
* The release notes you write are shown under *Show Details…* in the update pop-up.
* If the workflow failed and the release has no `WeightMaker-*.zip`, the app falls back to GitHub's source zip of the tag (no checksum).
* If `requirements.txt` changed, the updater runs `pip install -r requirements.txt` in the app's `.venv` after copying the files.
* If the tests fail the workflow stops and nothing is attached; fix and publish a new tag (delete the bad release and tag if you want to reuse the number).

## Testing an update locally

```
python tools/build_release.py v0.2.0 dist     # build the same zip the workflow makes
python -m weightmaker.updater check           # show installed vs latest release
```
