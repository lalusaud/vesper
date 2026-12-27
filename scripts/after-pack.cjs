/**
 * electron-builder afterPack hook — ad-hoc sign the macOS app bundle.
 *
 * The build is configured with `identity: null` (no Apple Developer ID), so
 * electron-builder skips code signing. That leaves the bundle with only the
 * arm64 linker's ad-hoc signature on the raw executable and no sealed
 * resources — an *invalid* signature. macOS Gatekeeper reports such a bundle
 * as "Vesper is damaged and can't be opened" when it is downloaded from a DMG.
 *
 * Ad-hoc signing the whole bundle here (after packaging, before the DMG is
 * built) gives it a complete, valid signature structure. The app is still not
 * notarized, so Gatekeeper asks for a one-time approval (System Settings →
 * Open Anyway), or the quarantine flag can be stripped with `xattr -cr`.
 *
 * If a real signing identity is ever provided (CSC_LINK / CSC_NAME), electron-
 * builder signs the bundle properly and this hook leaves it untouched.
 */
const { execFileSync } = require('child_process');
const path = require('path');

async function afterPack(context) {
  if (context.electronPlatformName !== 'darwin') return;
  if (process.env.CSC_LINK || process.env.CSC_NAME) {
    console.log('[after-pack] signing identity configured; leaving signing to electron-builder');
    return;
  }

  const appPath = path.join(context.appOutDir, context.packager.appInfo.productFilename + '.app');

  // Leave the bundle alone if it already verifies whole (e.g. a Developer ID run).
  try {
    execFileSync('codesign', ['--verify', '--deep', '--strict', appPath], { stdio: 'ignore' });
    console.log('[after-pack] ' + path.basename(appPath) + ' already verifies; skipping ad-hoc sign');
    return;
  } catch (err) {
    // Not sealed yet — seal it ad-hoc below.
  }

  console.log('[after-pack] ad-hoc signing ' + path.basename(appPath));
  execFileSync('codesign', ['--force', '--deep', '--sign', '-', appPath], { stdio: 'inherit' });
  // Fail the build loudly if the fallback signature is not valid.
  execFileSync('codesign', ['--verify', '--deep', '--strict', appPath], { stdio: 'inherit' });
}

// Export for electron-builder's hook loader (handles both `module.exports` and
// `exports.default` resolution).
module.exports = afterPack;
module.exports.default = afterPack;