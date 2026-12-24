import unittest

import weird_lms


class PackageSkeletonTest(unittest.TestCase):
    def test_package_imports(self):
        self.assertEqual(weird_lms.__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
