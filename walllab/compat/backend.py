import sys

import walllab.inference.backend as implementation

sys.modules[__name__] = implementation
