#include "../InitialConditions.h"
#include "hyperbolic/policy/HyperbolicPolicy_GLMMHD.h"

namespace dyablo{

class InitialConditions_MHD_blast : public InitialConditions
{
protected:
  using Policy = HyperbolicPolicy_GLMMHD;

  ForeachCell& foreach_cell;
  typename Policy::Params policy_params;

    // blast problem parameters
  const int ndim;
  const real_t blast_radius;
  const real_t blast_center_x;
  const real_t blast_center_y;
  const real_t blast_center_z;
  const real_t blast_density_in;
  const real_t blast_density_out;
  const real_t blast_pressure_in;
  const real_t blast_pressure_out;
  const real_t blast_B;
  const real_t blast_B_angle;
  const int blast_nx;
  const int blast_ny;
  const int blast_nz;
  const real_t error_max;
  const real_t xmin, xmax;
  const real_t ymin, ymax;
  const real_t zmin, zmax;    
  const real_t gamma0, smallr, smallc, smallp;
  
  public:

  InitialConditions_MHD_blast( 
    ConfigMap& configMap,
    ForeachCell& foreach_cell,
    Timers& timers ) 
    : foreach_cell(foreach_cell),
      policy_params(Policy::getParams(configMap)),
      ndim( configMap.getValue<int>("mesh", "ndim", 3) ),
      // Length are scaled by quadrant width (0.5,0.5,0.5 is center of quadrant when blast_n* != 1)
      blast_radius ( configMap.getValue<real_t>("blast","radius", 0.1) ),
      blast_center_x ( configMap.getValue<real_t>("blast","center_x", 0.5) ),
      blast_center_y ( configMap.getValue<real_t>("blast","center_y", 0.5) ),
      blast_center_z ( configMap.getValue<real_t>("blast","center_z", 0.5) ),
      blast_density_in ( configMap.getValue<real_t>("blast","density_in", 1.0) ),
      blast_density_out ( configMap.getValue<real_t>("blast","density_out", 1.0) ),
      blast_pressure_in ( configMap.getValue<real_t>("blast","pressure_in", 10.0) ),
      blast_pressure_out ( configMap.getValue<real_t>("blast","pressure_out", 0.1) ),
      blast_B ( configMap.getValue<real_t>("blast", "blast_B", 1.0) ),
      blast_B_angle ( configMap.getValue<real_t>("blast", "blast_alpha", 0.785398) ),
      // Number of quadrants in each direction
      blast_nx ( configMap.getValue<int>("blast", "blast_nx", 1) ),
      blast_ny ( configMap.getValue<int>("blast", "blast_ny", 1) ),
      blast_nz ( configMap.getValue<int>("blast", "blast_nz", 1) ),  
      error_max(configMap.getValue<real_t>("amr", "error_max", 0.8)),      
      xmin( configMap.getValue<real_t>("mesh", "xmin", 0.0) ), xmax( configMap.getValue<real_t>("mesh", "xmax", 1.0) ),
      ymin( configMap.getValue<real_t>("mesh", "ymin", 0.0) ), ymax( configMap.getValue<real_t>("mesh", "ymax", 1.0) ),
      zmin( configMap.getValue<real_t>("mesh", "zmin", 0.0) ), zmax( configMap.getValue<real_t>("mesh", "zmax", 1.0) ),
      gamma0 ( configMap.getValue<real_t>("hydro","gamma0", 1.4) ),
      smallr ( configMap.getValue<real_t>("hydro","smallr", 1e-10) ),
      smallc ( configMap.getValue<real_t>("hydro","smallc", 1e-10) ),
      smallp ( smallc*smallc / gamma0 )
    {}

    void init( UserData& U_ )
    {
      // Dummy scalar-simulation data
      ScalarSimulationData s{};
      s.set<real_t>("dt", 0.0);
      Policy policy = Policy{policy_params, s};

      {
        std::set<std::string> new_fields;
        auto fields_info = HyperbolicPolicy_ConsGLMMHDState::getFieldsInfo();
        for (auto &f : fields_info)
          if (!U_.has_field(f.name))
            new_fields.insert(f.name);
        U_.new_fields(new_fields);
      }

      auto U = policy.getUin(U_);
      auto cellmetadata = foreach_cell.getCellMetaData();


      const real_t gamma0 = this->gamma0;
      const int    blast_nx           = this->blast_nx;
      const int    blast_ny           = this->blast_ny;
      const int    blast_nz           = this->blast_nz;
      const real_t blast_B_angle      = this->blast_B_angle;
      const real_t blast_B            = this->blast_B;
      const int    ndim               = this->ndim;
      const real_t blast_density_in   = this->blast_density_in;
      const real_t blast_density_out  = this->blast_density_out;
      const real_t blast_pressure_in  = this->blast_pressure_in;
      const real_t blast_pressure_out = this->blast_pressure_out;
      const real_t blast_radius       = this->blast_radius;

      foreach_cell.foreach_cell( "InitialConditions_MHD_blast::init", U.getShape(),
        KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
      {
        auto pos = cellmetadata.getCellCenter(iCell);
        const real_t x = pos[IX];
        const real_t y = pos[IY];
        const real_t z = pos[IZ];

        // Quadrant size
        real_t qsx = 1.0 / blast_nx;
        real_t qsy = 1.0 / blast_ny;
        real_t qsz = (ndim == 3 ? 1.0 / blast_nz : 1.0);
        real_t qs = FMIN(qsx, FMIN( qsy, qsz ) );
        real_t radius = blast_radius*qs;

        // Quadrant logical position
        int qix = (int)(x / qsx);
        int qiy = (int)(y / qsy);
        int qiz = (int)(z / qsz);

        // Quadrant physical center
        real_t qcx = (qix+0.5)*qsx;
        real_t qcy = (qiy+0.5)*qsy;
        real_t qcz = (qiz+0.5)*qsz;

        const real_t Bx = blast_B * cos(blast_B_angle);
        const real_t By = blast_B * sin(blast_B_angle);

        real_t r2 = (x-qcx)*(x-qcx) + (y-qcy)*(y-qcy);
        if (ndim == 3) 
          r2 += (z-qcz)*(z-qcz);
       
        HyperbolicPolicy_ConsGLMMHDState res{};
        res.Bx = Bx;
        res.By = By;
        res.Bz = 0.0;

        real_t Emag = 0.5 * (Bx*Bx+By*By); 

        if (r2 < radius*radius) {
          res.rho = blast_density_in;
          res.e_tot = Emag + blast_pressure_in/(gamma0-1.0);
          res.rho_S = blast_pressure_in / Kokkos::pow(res.rho, gamma0-1.0);
        } else {
          res.rho = blast_density_out;
          res.e_tot = Emag + blast_pressure_out/(gamma0-1.0);
          res.rho_S = blast_pressure_out / Kokkos::pow(res.rho, gamma0-1.0);
        }

        policy.setConsState(U, iCell, res);
      });
    }
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_MHD_blast, 
                 "MHD_blast");