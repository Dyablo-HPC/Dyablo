#include "SourceUpdate_base.h"
#include "ionization/Ionization_utils.h"

namespace dyablo{

namespace{
  enum VarIndex_Chem{ Irho, Ie_tot, Irho_vx, Irho_vy, Irho_vz, Ie_rad, Ifx_rad, Ify_rad, Ifz_rad, Irho_HII, Izreion,Isrc };
}


/**
 * @brief Ionization 'Chem' source term
 */
class SourceUpdate_Ionization_Chem : public SourceUpdate
{
private:
  ForeachCell& foreach_cell;
  Timers& timers;

  real_t gamma0;
  real_t subcycling_frac_change;
  real_t subcycling_nitmax;
  real_t spawn_rate_physical;
  real_t sigma_n_c;
  real_t sigma_e_c;
  real_t typical_energy;
  real_t small_erad;
  real_t c_rad;
  real_t temperature_bb;

  using Volume_over_time = decltype( Units::code_units().getUnit<Units::Volume>()/Units::code_units().getUnit<Units::Time>() );
  using Joule_Volume_over_time = decltype( Units::code_units().getUnit<Units::Energy>() * Units::code_units().getUnit<Units::Volume>()/Units::code_units().getUnit<Units::Time>() );
  using PhotonRate = decltype( Units::mol()/Units::s()/Units::kg());
  using PhotonDensity = decltype(Units::mol()/Units::m3());
  using AtomDensity = PhotonDensity;
  using EnergyUnit = Units::Energy;

  using Joule_over_Temperature = decltype( Units::code_units().getUnit<Units::Energy>() /Units::code_units().getUnit<Units::Temperature>() );
  real_t xmin,xmax,ymin,ymax,zmin,zmax;

public:
  SourceUpdate_Ionization_Chem(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  : foreach_cell(foreach_cell),
    timers(timers),

    gamma0(configMap.getValue<real_t>("hydro", "gamma0", 1.666)),
    subcycling_frac_change(configMap.getValue<real_t>("rad", "subcycling_frac_change", 0.1)),
    subcycling_nitmax(configMap.getValue<real_t>("rad", "subcycling_nitmax", 1000)),
    spawn_rate_physical(configMap.getValue_in_code_unit<PhotonRate>("rad", "spawn_rate", 1e10)),  // photons/s/kg
    small_erad(configMap.getValue<real_t>( "rad", "small_erad", 1e30 )),
    c_rad(configMap.getValue_in_code_unit<Units::Velocity>("rad", "c_rad", "speedoflight")),
    temperature_bb(configMap.getValue_in_code_unit<Units::Temperature>("rad", "temp_black_body", 1e5)),
    xmin( configMap.getValue<real_t>("mesh", "xmin", 0.0) ),
    xmax( configMap.getValue<real_t>("mesh", "xmax", 0.0) ),
    ymin( configMap.getValue<real_t>("mesh", "ymin", 0.0) ),
    ymax( configMap.getValue<real_t>("mesh", "ymax", 0.0) ),
    zmin( configMap.getValue<real_t>("mesh", "zmin", 0.0) ),
    zmax( configMap.getValue<real_t>("mesh", "zmax", 0.0) )
  {
    // Compute sigma_n, sigma_e and typical energy in code units
    auto s = computeSigma(this->temperature_bb);
    this->sigma_n_c = (s.sn * Units::m2()).convert_to(Units::code_units().getUnit<Units::Area>()) * this->c_rad;
    this->sigma_e_c = (s.se * Units::m2()).convert_to(Units::code_units().getUnit<Units::Area>()) * this->c_rad;
    this->typical_energy = (s.etyp * Units::eV()).convert_to(Units::code_units().getUnit<Units::Energy>());
  }

  void update( UserData &U, ScalarSimulationData& scalar_data)
  {
    ForeachCell& foreach_cell = this->foreach_cell;

    timers.get("SourceUpdate_Ionization_Chem").start();

    UserData::FieldAccessor Uout = U.getAccessor( 
      {
        {"rho_next",    Irho    }, 
        {"e_tot_next",  Ie_tot  }, 
        {"rho_vx_next", Irho_vx },
        {"rho_vy_next", Irho_vy },
        {"rho_vz_next", Irho_vz }, 
        {"e_rad_next",  Ie_rad  }, 
        {"fx_rad_next", Ifx_rad },
        {"fy_rad_next", Ify_rad },
        {"fz_rad_next", Ifz_rad }, 
        {"rho_HII",     Irho_HII},
        {"zreion",      Izreion },
        {"src", Isrc},
      });

    // This entire function is in physical units now
    // We convert to comoving variables at the very end

    // New function (ongoing)
    real_t dt = scalar_data.get<real_t>("dt");
    real_t aexp = scalar_data.get<real_t>("aexp");

    real_t tleft = dt // Time left in dt
    real_t ddt = dt // First guess at sub-timestep lengths

    real_t subcycling_nitmax = this->subcycling_nitmax;

    // Initialize relevant variables for RC (units are probably wrong at the moment)

    real_t xHII = Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII)/Uout.at(iCell_Uout, VarIndex_Chem::Irho);

    // Derive pressure
    real_t rho_u = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vx);
    real_t rho_v = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vy);
    real_t rho_w = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vz);
    real_t gamma0 = this->gamma0;

    real_t e_cin = Units::supercomoving_to_physical<Units::Energy>(0.5 * (rho_u*rho_u + rho_v*rho_v + rho_w*rho_w)/rho, aexp);
    real_t e_tot = Units::supercomoving_to_physical<Units::Energy>(Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot, aexp);

    real_t pressure = (e_tot - e_cin)*(gamma0-1.0);

    // Derive temperature
    real_t kB = Units::constant_to_code_units(Units::KBOLTZ());
    real_t mu = 1.0 / (1.0 + xHII);
    real_t TK = pressure /( (gamma0 - 1.0) * 1.5 * nH * kB) * mu;
    real_t Tmu = TK / mu;

    // Local photon number density
    auto code_atom_density = Units::code_units().getUnit<AtomDensity>();
    auto code_length = Units::code_units().getUnit<Units::Length>();
    auto N_unit = Units::atom() / (code_length*code_length*code_length);
    real_t Np = (Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) * code_atom_density).convert_to(N_unit);

    // Local Flux
    real_t FpX = Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad);
    real_t FpY = Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad);
    real_t FpZ = Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad);


    // Temporary arameters (to be relocated elsewhere)

    real_t ctilde = this->c_rad;

    real_t x_MIN = 1e-20; // Minimum ionization fraction
    real_t x_FM = 1e-6; // Minimum ionization fraction at which to consider fraction
    real_t x_FRAC = 0.1;
    real_t one_over_x_FRAC = 1.0/x_FRAC;

    real_t smallNp = 1e-30; // Minimum photon density (rt_parameters.f90)
    real_t Np_MIN = 1e-13; // Minimum photon density at which to consider fraction
    real_t Np_FRAC = 0.2; 
    real_t one_over_Np_FRAC = 1.0/Np_FRAC;

    real_t Fp_MIN = 1e-13 * ctilde; // Minimum photon flux at which to consider fraction
    real_t Fp_FRAC = 0.5; 
    real_t one_over_Fp_FRAC = 1.0/Fp_FRAC;

    real_t Tmu_min_fix = 1.0e-2; // Minimum temperature Tmu (in K)
    real_t Tmu_MIN = 0.1; // Minimum temperature at which to consider fraction
    real_t Tmu_FRAC = 0.1;
    real_t one_over_Tmu_FRAC = 1.0/Tmu_FRAC;


    // Ensure variables are within bounds

    Tmu = std::max(Tmu, Tmu_min_fix);
    xHII = std::min(std::max(xHII, x_MIN));
    Np = std::max(Np_MIN, Np);

    real_t fred = std::sqrt(FpX*FpX + FpY*FpY + FpZ*FpZ)/(ctilde * Np);
    if (fred > 1.0)
    {
      FpX = FpX/fred;
      FpY = FpY/fred;
      FpZ = FpZ/fred;
    }

    real_t mH = Units::constant_to_code_units(Units::PROTON_MASS());

    
    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    foreach_cell.foreach_cell( "SourceUpdate_Ionization_Chem", Uout.getShape(), 
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell_Uout) 
    {
      [[maybe_unused]] auto size = cells.getCellSize(iCell_Uout);
      DYABLO_ASSERT_KOKKOS_DEBUG( size[IX] == size[IY] && size[IX] == size[IZ], "Only square cells supported" );
      real_t V = size[IX]*size[IY]*size[IZ];

      bool continue_loop = true;
      int nb_iter = 0;

      // current zreion value
      real_t zreion = Uout.at(iCell_Uout, VarIndex_Chem::Izreion);

      while (continue_loop && nb_iter <subcycling_nitmax)
      {

        // ------------------------------- cool_step() function from Ramses -------------------------------
        
        // real_t dt_ok = false;
        real_t dt_rec = ddt;

        // Define variables for update values (we use the notation from RAMSES)
        // We use these variables during the update, whicb allow use to systematically use the updated values, whevener available
        real_t dTmu = Tmu;
        real_t dxHII = xHII;
        real_t dNp = Np;
        real_t dFpX = FpX;
        real_t dFpY = FpY;
        real_t dFpZ = FpZ;

        // Local Gaz density
        real_t rho = Uout.at(iCell_Uout, VarIndex_Chem::Irho); // TODO : convert to physical and code units
        real_t nH = rho/mH;

        real_t xHI = std::max(1.0 - dxHII, x_MIN);
        real_t nHI = nH * xHI;
        real_t nHII = nH * dxHII;

        mu = 1.0 / (1.0 + dxHII); // Assume there is only hydrogen HI and HII
        TK = dTmu * mu;

        real_t ne = nH * dxHII;
        real_t neInit = ne;

        real_t fracMax = 0.0;


        // ------------ Update photon density and flux ------------

        real_t recRad = 0.0;
        real_t phAbs = 0.0;

        // Emision from gas
        real_t alpha = alpha_HII_A(TK) - alpha_HII_B(TK); // todo: define these functions
        recRad = recRad + alpha * nHII * ne

        // Absorption/Scattering of photons by gas
        real_t sigma_n_c = this->sigma_n_c; // TODO : to code units
        phAbs = nHI * sigma_n_c;
       
        // Time derivatives
        real_t dNpdt = (spawn_rate * dt_local * stell_mass * code_atom_density).convert_to(N_unit); // Increase the photons number density due to sources
        real_t dFpdt = 0.0; // No flux derivative (to check ?)

        // Update of N
        dNp = std::max(smallNp, (ddt * (recRad + dNpdt) + dNp) / (1.0 + ddt * phAbs));

        real_t dUU = abs(dNp - Np) / (Np + Np_MIN) * one_over_Np_FRAC;
        if (dUU > 1.0) // ddt is too big
        {
          ddt = ddt / 2.0;
          continue; // restart the loop with a small ddt
        }
        fracMax = max(fracMax, dUU);

        // Update of F
        dFpX = (ddt * dFpdt + dFpX) / (1.0 + ddt * phAbs);
        dFpY = (ddt * dFpdt + dFpY) / (1.0 + ddt * phAbs);
        dFpZ = (ddt * dFpdt + dFpZ) / (1.0 + ddt * phAbs);

        fred = std::sqrt(dFpX*dFpX + dFpY*dFpY + dFpZ*dFpZ)/(ctilde * dNp);
        if (fred > 1.0)
        {
          dFpX = dFpX/fred;
          dFpY = dFpY/fred;
          dFpZ = dFpZ/fred;
        }

        dUU = abs(dFpX - FpX) / abs(FpX + Fp_MIN) * one_over_Fp_FRAC;
        dUU = std::max(dUU, abs(dFpY - FpY) / abs(FpY + Fp_MIN) * one_over_Fp_FRAC);
        dUU = std::max(dUU, abs(dFpZ - FpZ) / abs(FpY + Fp_MIN) * one_over_Fp_FRAC);
        if (dUU > 1.0) // ddt is too big
        {
          ddt = ddt / 2.0;
          continue; // restart the loop with a small ddt
        }
        fracMax = max(fracMax, dUU);

        // ------------ Momentum transfer from photons to gas ?  ------------

        // This is where it is done in RAMSES


        // ------------ Update temperature ------------

        // Heating rate
        real_t Hrate = 0.0;

        real_t sigma_e_c = this->sigma_e_c;
        real_t ebar_HI = this->typical_energy; // units ?
        real_t eion_HI = 13.6 * Units::eV().convert_to(code_energy);

        real_t PHrate = sigma_e_c * ebar_HI - sigma_n_c * eion_HI;
        PHrate = max(PHrate, 0.0);
        Hrate = Hrate + dNp * nHI * PHrate;


        // Cooling rate

        // Coll. Ionization Cooling
        real_t ci_HI = zeta_HI(T) * ne * nHI; // TODO function
        real_t ci_HI_prime = dzeta_HI_dT(T) * ne * nHI; // TODO function

        // Collisional excitation cooling
        real_t ce_HI = psi_HI(T)* ne * nHI; // TODO function
        real_t ce_HI_prime = dpsi_HI_dT(T) * ne * nHI; // TODO function

        // Recombination Cooling
        real_t r_HII = eta_HII_A(T) * ne * nHII; // TODO function
        real_t r_HII_prime = deta_HII_A_dT(T) * ne * nHII; // TODO function

        // Bremsstrahlung
        real_t bre = theta(T) * ne * nHII; // TODO function
        real_t bre_prime = dtheta_dT(T) * ne * nHII; // TODO function

        // Compton Cooling
        real_t com = baromega(T, a_exp) * ne; // TODO function
        real_t com_prime = dbaromega_dT(T, a_exp) * ne; // TODO function

        // Overall Cooling
        real_t CoolRate = ci_HI + r_HII + ce_HI + com + bre;
        real_t dCooldT = ci_HI_prime + r_HII_prime + ce_HI_prime + com_prime + bre_prime;

        real_t dCdTmu = dCdT * mu;


        // Total rate
        real_t X_nHkb = 1.0 / (1.5 * nH * kB);
        real_t rate = X_nHkb * (Hrate - Crate);
        real_t dRate = -X_nHkb * (dCdTmu);

        // First order dt constrain
        dUU = std::abs(std::max(Tmu_min_fix, Tmu + rate * ddt) - Tmu);

        // New Tmu value
        dTmu = std::max(Tmu_min_fix, Tmu + rate*ddt/(1.0 - dRate*ddt));
        dUU = std::max(dUU, std::abs(dTmu - Tmu)) / (Tmu + Tmu_MIN) * one_over_Tmu_FRAC;
        if (dUU > 1.0) // ddt is too big
        {
          ddt = ddt / 2.0;
          continue; // restart the loop with a small ddt
        }
        fracMax = max(fracMax, dUU);
        TK = dTmu * mu;


        // ------------ Update hydrogen ------------

        // Update xHI (even if there is no H2, for stability)
        alpha = alpha_HII_A(TK); // TODO function
        real_t beta = beta_HI(TK); // TODO function
        real_t cr = alpha * ne * dxHII // HI creation

        real_t photoRate = 0.0;
        photoRate = sigma_n_c  * dNp;
        real_t de = beta * ne + photoRate;

        real_t dxHI = (cr * ddt + xHI) / (1.0 + de * ddt);
        dxHI = std::min(std::max(dxHI, x_MIN), 1.0);

        // Update xHII
        cr = (beta * ne + photoRate) * dxHI;
        de = alpha * ne;

        dxHII = (cr * ddt + dxHII) / (1.0 + de * ddt);
        dxHII = std::min(std::max(dxHII, x_MIN), 1.0);

        // Atomic conservation of H
        real_t x_tot = dxHI + dxHII;
        dxHI = dxHI / x_tot;
        dxHII = dxHII / x_tot;

        // Check timestep for hydrogen update
        dUU = 0.0
        dUU = std::max(dUU, std::abs((dxHI - xHI) / (xHI + x_FM)));
        dUU = std::max(dUU, std::abs(dxHII - xHII) / (xHII + x_FM)) * one_over_x_FRAC;
        if (dUU > 1.0) // ddt is too big
        {
          ddt = ddt / 2.0;
          continue; // restart the loop with a small ddt
        }
        fracMax = max(fracMax, dUU);


        // Check fractional change in election abundance
        ne = nH * dxHII;
        dUU = abs((ne - neInit)) / (neInit + x_FM) * one_over_x_FRAC;
        if (dUU > 1.0) // ddt is too big
        {
          ddt = ddt / 2.0;
          continue; // restart the loop with a small ddt
        }
        fracMax = max(fracMax, dUU);

        // Check if we are safe to use a bigger timestep in next iteration
        if (fracMax < 0.5)
        {
          dt_rec = ddt * 2.0;
        }
        else
        {
          dt_rec = ddt;
        }


        // ------------------------------- Update variables -------------------------------

        Tmu = dTmu;
        xHII = dxHII;
        Np = dNp;
        FpX = dFpX;
        FpY = dFpY;
        FpZ = dFpZ;

        nb_iter += 1;
        tleft = tleft - ddt;
        if (tleft <= 0.0)
        {
          continue_loop = false;
        }

        ddt = std::min(dt_rec, tleft);

      }


      

      // ------------------------------- Save final variables at the end of the TC cycle -------------------------------

      // TODO : placeholder for now
      // Switch from physical code units to user comoving units

      mu = 1.0 / (1.0 + xHII);
      TK = Tmu * mu;
      real_t pressure_new = (gamma0 - 1.0) * 1.5 * nH*(1.0+xHII) * kB * TK
      real_t e_tot_new = e_cin + pressure_new/(gamma0-1.0);

      // Store results
      Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) = (Np * N_unit).convert_to(code_atom_density); 
      Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad) = FpX;
      Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad) = FpY;
      Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad) = FpZ;
      Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII) = xHII * rho;
      Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot) = e_tot_new;

      if((zreion>0)&&(xnew>0.5)){
        //record the reionization redshift
        real_t local_zreion = 1.0/aexp -1.0;
        Uout.at(iCell_Uout, VarIndex_Chem::Izreion) = local_zreion;
      }

    }
    );



    


    // // --------------------- Old function (to be removed) ---------------------

    // real_t dt = scalar_data.get<real_t>("dt");
    // real_t aexp = scalar_data.get<real_t>("aexp");

    // real_t sigma_n_c = Units::physical_to_supercomoving<Volume_over_time>(this->sigma_n_c, aexp);  // Area * velocity = volume/time
    // real_t sigma_e_c = Units::physical_to_supercomoving<Volume_over_time>(this->sigma_e_c, aexp);  // Area * velocity = volume/time
    // real_t typical_energy = Units::physical_to_supercomoving<Units::Energy>(this->typical_energy, aexp);
    // real_t spawn_rate = Units::physical_to_supercomoving<PhotonRate>(this->spawn_rate_physical, aexp);

    // real_t ctilde = Units::physical_to_supercomoving<Units::Velocity>(this->c_rad, aexp);
    // real_t small_erad = this->small_erad;

    // real_t gamma0 = this->gamma0;
    // real_t subcycling_frac_change = this->subcycling_frac_change;
    // real_t subcycling_nitmax = this->subcycling_nitmax;

    // real_t kboltz_cu_phys = Units::constant_to_code_units(Units::KBOLTZ());
    // // real_t kboltz_cu = Units::constant_to_code_units(Units::KBOLTZ());

    // real_t kboltz_cu = Units::physical_to_supercomoving<Joule_over_Temperature>(kboltz_cu_phys, aexp); // covert to comobile


    // real_t proton_mass_cu = Units::constant_to_code_units(Units::PROTON_MASS());

    // auto code_length = Units::code_units().getUnit<Units::Length>();
    // auto N_unit = Units::atom() / (code_length*code_length*code_length); 
    // auto code_density = Units::code_units().getUnit<Units::Density>();
    // auto code_atom_density = Units::code_units().getUnit<AtomDensity>();
    // auto code_temperature = Units::code_units().getUnit<Units::Temperature>();
    // Volume_over_time code_volume_over_time = Units::code_units().getUnit<Volume_over_time>();
    // Joule_Volume_over_time code_joule_volume_over_time = Units::code_units().getUnit<Joule_Volume_over_time>();
    // EnergyUnit code_energy = Units::code_units().getUnit<Units::Energy>();

    // ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

  //   foreach_cell.foreach_cell( "SourceUpdate_Ionization_Chem", Uout.getShape(), 
  //     KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell_Uout) 
  //   {
  //     [[maybe_unused]] auto size = cells.getCellSize(iCell_Uout);
  //     DYABLO_ASSERT_KOKKOS_DEBUG( size[IX] == size[IY] && size[IX] == size[IZ], "Only square cells supported" );
  //     real_t V = size[IX]*size[IY]*size[IZ];

  //     // Local Gaz density
  //     real_t rho = Uout.at(iCell_Uout, VarIndex_Chem::Irho);

  //     // Local atom number density
  //     auto nH_u = rho*code_density / Units::PROTON_MASS() * Units::atom();
  //     real_t nH = nH_u.convert_to( N_unit );  // atom / length^3

  //     // Local photon number density
  //     real_t N = (Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) * code_atom_density).convert_to(N_unit);
  //     real_t N_new = N;

  //     // Local Flux
  //     real_t FX_old = Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad);
  //     real_t FY_old = Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad);
  //     real_t FZ_old = Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad);
  //     real_t FX_new = FX_old;
  //     real_t FY_new = FY_old;
  //     real_t FZ_new = FZ_old;

  //     // Local ionisation fraction
  //     real_t x_old = Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII)/Uout.at(iCell_Uout, VarIndex_Chem::Irho);
  //     real_t xnew = x_old;

  //     // Derive pressure
  //     real_t e_tot = Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot);
  //     real_t rho_u = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vx);
  //     real_t rho_v = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vy);
  //     real_t rho_w = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vz);
  //     real_t e_cin = 0.5 * (rho_u*rho_u + rho_v*rho_v + rho_w*rho_w)/rho;
  //     real_t pressure = (e_tot - e_cin)*(gamma0-1.0);

  //     real_t e_tot_new = e_tot;

  //     // Derive temperature (comobile)
  //     real_t temp_old = pressure /( (gamma0 - 1.0) * 1.5 * nH*(1+x_old) * kboltz_cu);
  //     real_t temp_new = temp_old;

  //     // Local timeStep
  //     real_t dt_local = dt;
  //     real_t time_sum = 0;
  //     int nb_iter = 0;

  //     // local source (mass density of stars already in code units)
  //     real_t src_contrib = Uout.at(iCell_Uout, VarIndex_Chem::Isrc); // in code mass / volume
  //     real_t stell_mass = src_contrib; // in code_units

  //     //current zreion value
  //     real_t zreion = Uout.at(iCell_Uout, VarIndex_Chem::Izreion);

  //     // Sub-cycling. We stop when we reach the expected time step
  //     while( time_sum<dt && nb_iter <subcycling_nitmax){
  //       // Increase the photons number density due to sources
  //       real_t deltaN = (spawn_rate * dt_local * stell_mass * code_atom_density).convert_to(N_unit);
  //       N_new = N + deltaN;   // mol/s/kg * s * kg/V => mol/V 
  //    // N = N + (dt_local*spawn_rate/V * code_atom_density).convert_to(N_unit);  // stromgren

  //       real_t temp_old_phy = Units::supercomoving_to_physical<Units::Temperature>(temp_old, aexp);

  //       temp_old_phy = (temp_old_phy * code_temperature).convert_to(Units::K());
  //       real_t beta   = get_beta_cu_comoving(temp_old_phy, code_volume_over_time, aexp);
  //       real_t alpha  = get_alpha_a_cu_comoving(temp_old_phy, code_volume_over_time, aexp);
  //       real_t alphab = get_alpha_b_cu_comoving(temp_old_phy, code_volume_over_time, aexp);
        
  //       // Compute new ionisation fraction
  //       xnew = solve_raphson_newton(x_old, alpha, alphab, beta, sigma_n_c, nH, N_new, dt_local);
       
  //       // Compute new N value (equation 5 from  Aubert & Teyssier 2008)
  //       //N_new = N_new - nH*(xnew-x_old)+ beta*nH*nH*(1.-xnew)*xnew*dt_local - alphab*nH*nH*xnew*xnew*dt_local ;
  //       N_new = (N_new + xnew*xnew*nH*nH *(alpha-alphab)) / ( 1 + dt_local * sigma_n_c * nH * (1-xnew) );
     
  //       // Avoid negative values
  //       if(N_new<0) N_new = small_erad;

  //       // Update fluxes
  //       real_t fact = 1.0 + sigma_n_c*nH*dt_local*(1-xnew); //fact is dimensionless
  //       FX_new = FX_old/fact;
  //       FY_new = FY_old/fact;
  //       FZ_new = FZ_old/fact;

  //       real_t F = sqrt(FX_new*FX_new + FY_new*FY_new + FZ_new*FZ_new);
  //       real_t Fred = F/(ctilde*N_new);

  //       if(Fred > 1.0){
  //         FX_new = FX_new/F*ctilde*N_new;
  //         FY_new = FY_new/F*ctilde*N_new;
  //         FZ_new = FZ_new/F*ctilde*N_new;
  //       }

  //       // Compute cooling/heating effects and derive new temperature

  //       // typical_energy is comoving
  //       // sigma_e_c comoving
  //       // heating_rate_cu_comoving might works by happenstance ?

  //       const real_t c_rate = cooling_rate_density_cu_comoving(temp_old_phy, nH, xnew, code_joule_volume_over_time, aexp);
  //       const real_t h_rate = heating_rate_cu_comoving(nH, xnew, N, sigma_n_c, sigma_e_c, typical_energy, code_energy, aexp);  // Here we use the non-updated N value

  //       const real_t coef = 2. * (h_rate - c_rate) * dt_local / (3.0 * nH * (1.0 + xnew) * kboltz_cu); // pas COMOBILE
  //       temp_new = FMAX((coef + temp_old) / (1.0 + xnew - x_old), 0.01);

       
  //       // Check if the temperature varies more than x%
  //       real_t temp_variation = abs(temp_new - temp_old) / abs(temp_old);

  //     if(temp_variation >= subcycling_frac_change){
  //         dt_local /= 2;
        
  //       }
  //       else{
  //         temp_old = temp_new;
  //         x_old = xnew;
  //         N = N_new;
  //         FX_old = FX_new;
  //         FY_old = FY_new;
  //         FZ_old = FZ_new;
          
  //         time_sum += dt_local;

  //         if(temp_variation < subcycling_frac_change/2)
  //             dt_local *= 2;

  //         // Adjust the last time step to not exceed the total time step
  //         if(time_sum + dt_local > dt)
  //           dt_local = dt - time_sum; 
  //       } 
  //         nb_iter++;

  //     } // end while

  //     // Update e_tot value

  //     // temp_new = Units::physical_to_supercomoving<Temperature>(temp_new_phy, aexp);

  //     // comobile
  //     real_t pressure_new = (gamma0 - 1.0) * 1.5 * nH*(1+xnew) * kboltz_cu * temp_new;
  //     e_tot_new = e_cin + pressure_new/(gamma0-1.0);

  //     // Store results
  //     Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) = (N_new * N_unit).convert_to(code_atom_density); 
  //     Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad) = FX_new;
  //     Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad) = FY_new;
  //     Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad) = FZ_new;
  //     Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII) = xnew * rho;
  //     Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot) = e_tot_new;

  //     if((zreion>0)&&(xnew>0.5)){
  //       //record the reionization redshift
  //       real_t local_zreion = 1.0/aexp -1.0;
  //       Uout.at(iCell_Uout, VarIndex_Chem::Izreion) = local_zreion;
  //     }

  //   }
  // ); 
   // Compute xion mean
    real_t xion_mean = 0.;
    const int mpi_rank = foreach_cell.get_amr_mesh().getRank();
    auto communicator = foreach_cell.get_amr_mesh().getMpiComm();


    foreach_cell.reduce_cell("Compute xion_mean", Uout.getShape(),
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell, real_t & update_xion_mean)
    {
      auto size = cells.getCellSize(iCell);
      const real_t xion = Uout.at(iCell, Irho_HII)/Uout.at(iCell, Irho);
      update_xion_mean += xion * size[IX] * size[IY] * size[IZ];
    }, Kokkos::Sum<real_t>(xion_mean));

    const real_t Vtot = (xmax - xmin) * (ymax - ymin) * (zmax - zmin);
    communicator.MPI_Allreduce( &xion_mean, &xion_mean, 1, MpiComm::MPI_Op_t::SUM );
    xion_mean /= Vtot;
    scalar_data.set<real_t>("xion_mean", xion_mean);

    timers.get("SourceUpdate_Ionization_Chem").stop();
  }
};


} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_Ionization_Chem, 
                  "SourceUpdate_Ionization_Chem" );