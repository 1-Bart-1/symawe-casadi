/* The C headers in a program of C: what a function refuses and why. */
#include <string.h>

#include "vortex_step_method.h"
#include "vsm_airfoil.h"

int main(void) {
    struct vsm_shrink_wrap_settings wrap;
    double wind[3], speed = 10, level = 0;
    vsm_directions none = {0, 0};
    vsm_default_shrink_wrap_settings(&wrap);
    if (wrap.n_points < 1 || vsm_wind(none, &speed, &level, &level, wind) || wind[0] != 10)
        return 1;
    return vsm_read_contour("no such file", 0, NULL, NULL, NULL) != -1
           || strlen(vsm_last_error()) == 0;
}
