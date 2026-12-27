import sys

import walllab.data.cohorts as implementation

if __name__ == "__main__":
    implementation.main()
else:
    implementation.build_mid_v2_cohort = implementation.build_segmented_cohort
    implementation.build_wall45 = implementation.build_pairs
    sys.modules[__name__] = implementation
