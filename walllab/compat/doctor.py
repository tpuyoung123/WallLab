import sys

import walllab.tools.doctor as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
