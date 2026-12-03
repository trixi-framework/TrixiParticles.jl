# Keep the four original method IDs so their saved shear-wave histories can be
# compared directly. `:none` always means no density/gradient correction; the
# transport velocity and physical viscosity remain enabled.
const shear_cases = (wc_none=(:wcsph_summation, :none, :sun_fixed),
                     wc_shepard=(:wcsph_summation, :shepard, :sun_fixed),
                     sun=(:wcsph_summation, :shepard_gradient, :sun_fixed),
                     wc_shepard_mixed=(:wcsph_summation, :shepard_mixed, :sun_fixed),
                     strain=(:wcsph_summation, :shepard_gradient, :strain_c36),
                     auto=(:wcsph_summation, :shepard_gradient, :separation),
                     tvf=(:wcsph_summation, :shepard_gradient, :tvf),
                     projected2=(:wcsph_summation, :shepard_gradient, :projection2),
                     projected=(:wcsph_summation, :shepard_gradient, :projection5),
                     edac_none=(:edac_summation, :none, :sun_fixed),
                     edac_gradient=(:edac_summation, :gradient, :sun_fixed),
                     edac_mixed=(:edac_summation, :mixed, :sun_fixed),
                     edac=(:edac_summation, :shepard_gradient, :sun_fixed),
                     ec_none=(:edac_continuity, :none, :sun_fixed),
                     ec_gradient=(:edac_continuity, :gradient, :sun_fixed),
                     ec_mixed=(:edac_continuity, :mixed, :sun_fixed),
                     wc_cont_none=(:wcsph_continuity, :none, :sun_fixed),
                     wc_cont_gradient=(:wcsph_continuity, :gradient, :sun_fixed),
                     wc_cont_mixed=(:wcsph_continuity, :mixed, :sun_fixed))
