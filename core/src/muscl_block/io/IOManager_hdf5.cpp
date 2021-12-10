#include "muscl_block/io/IOManager_hdf5.h"

#include "muscl_block/utils_block.h"
#include "shared/io_utils.h"
#include "shared/HDF5_IO.h"

#include "utils/monitoring/Timers.h"

namespace dyablo { 
namespace muscl_block {

struct IOManager_hdf5::Data{
  const ConfigMap& configMap;
  const HydroParams& params;  
  AMRmesh& pmesh;
  const id2index_t fm;
  uint32_t bx, by, bz; 
  Timers& timers;  
  HDF5_Writer hdf5_writer;
};

IOManager_hdf5::IOManager_hdf5(
  const ConfigMap& configMap,
  const HydroParams& params, 
  AMRmesh& pmesh,
  const id2index_t& fm,
  uint32_t bx, uint32_t by, uint32_t bz,
  Timers& timers )
 : pdata(new Data
    {configMap, 
    params, 
    pmesh, 
    fm,
    bx, by, bz,
    timers,
    HDF5_Writer( &pmesh, configMap, params )})
{ 
}

IOManager_hdf5::~IOManager_hdf5()
{}

void IOManager_hdf5::save_snapshot( const DataArrayBlock& U, const DataArrayBlock& Ughost, const ParticleArray& tracers, uint32_t iter, real_t time )
{
  const id2index_t& fm = pdata->fm;
  const ConfigMap& configMap = pdata->configMap;
  const HydroParams& params = pdata->params;
  HDF5_Writer* hdf5_writer = &(pdata->hdf5_writer);

  // a map containing ID and name of the variable to write
  str2int_t names2index; // this is initially empty
  build_var_to_write_map(names2index, params, configMap);

  // prepare output filename
  std::string outputPrefix = configMap.getString("output", "outputPrefix", "output");
  std::string outputDir = configMap.getString("output", "outputDir", "./");
  
  // prepare suffix string
  std::ostringstream strsuffix;
  strsuffix << "iter";
  strsuffix.width(7);
  strsuffix.fill('0');
  strsuffix << iter;

  // actual writing
  {
    DataArrayBlock::HostMirror Uhost = Kokkos::create_mirror_view(U);
    // copy device data to host
    Kokkos::deep_copy(Uhost, U);

    hdf5_writer->update_mesh_info();

    // open the new file and write our stuff
    std::string basename = outputPrefix + "_" + strsuffix.str();
    
    hdf5_writer->open(basename, outputDir);
    hdf5_writer->write_header(time);

    // write user the fake data (all scalar fields, here only one)
    hdf5_writer->write_quadrant_attribute(Uhost, fm, names2index);

    // check if we want to write velocity or rhoV vector fields
    std::string write_variables = configMap.getString("output", "write_variables", "");
    // if (write_variables.find("velocity") != std::string::npos) {
    //   hdf5_writer->write_quadrant_velocity(U, fm, false);
    // } else if (write_variables.find("rhoV") != std::string::npos) {
    //   hdf5_writer->write_quadrant_velocity(U, fm, true);
    // } 
    
    if (write_variables.find("Mach") != std::string::npos) {
      // mach number will be recomputed from conservative variables
      // we could have used primitive variables, but since here Q
      // may not have the same size, Q may need to be resized
      // and recomputed anyway.
      hdf5_writer->write_quadrant_mach_number(Uhost, fm);
    }

    if (write_variables.find("P") != std::string::npos) {
      hdf5_writer->write_quadrant_pressure(Uhost, fm);
    }

    if (write_variables.find("iOct") != std::string::npos)
      hdf5_writer->write_quadrant_id(Uhost);

    // TODO clean this up
    FILE *fd = hdf5_writer->m_xdmf_file;
    // Close grid for cells
    fprintf(fd, "    </Grid>\n");

    std::string particle_grid_name = "Particles";
    std::string h5_filepath = hdf5_writer->m_basename;
    uint32_t particle_count = tracers.extent(0);
    uint32_t particle_count_global = particle_count;
    uint32_t first_local_particle = 0;

    fprintf(fd, "    <Grid Name=\"%s\" GridType=\"Uniform\">\n", particle_grid_name.c_str());
    fprintf(fd, "      <Time TimeType=\"Single\" Value=\"%g\" />\n", time);
    fprintf(fd, "      <Topology TopologyType=\"PolyVertex\" NodesPerElement=\"1\" NumberOfElements=\"%u\"  />\n", particle_count);
    fprintf(fd, "      <Geometry GeometryType=\"XYZ\">\n");
    fprintf(fd, "        <DataItem Dimensions=\"%u 3\" NumberType=\"Float\" Precision=\"4\" Format=\"HDF\">\n", particle_count);
    fprintf(fd, "         %s.h5:/particle_coordinates\n", h5_filepath.c_str());
    fprintf(fd, "        </DataItem>\n");
    fprintf(fd, "      </Geometry>\n");

    std::string attribute_name = "particle_vel";
    fprintf(fd, "      <Attribute Name=\"%s\" AttributeType=\"Vector\" Center=\"Node\">\n",attribute_name.c_str());
    fprintf(fd, "        <DataItem NumberType=\"Float\" Precision=\"4\" Format=\"HDF\" Dimensions=\"%u 3\">\n", particle_count);
    fprintf(fd, "         %s.h5:/%s\n", h5_filepath.c_str(), attribute_name.c_str());
    fprintf(fd, "        </DataItem>\n");
    fprintf(fd, "      </Attribute>\n");
    fprintf(fd, "    </Grid>\n");
    
    // get prepared for hdf5 writing
    hsize_t dims[2] = {0, 0};
    hsize_t count[2] = {0, 0};
    hsize_t start[2] = {0, 0};

    // get the dimensions and offset of the node coordinates array
    dims[0] = particle_count_global;
    dims[1] = 3;

    count[0] = particle_count;
    count[1] = 3;

    // get global index of the first octant of current mpi processor
    start[0] = first_local_particle;
    start[1] = 0;

    Kokkos::View<float*[3], Kokkos::LayoutRight> ppos("particle_coordinates", particle_count);
    Kokkos::View<float*[3], Kokkos::LayoutRight> pvel("particle_vel", particle_count);
    Kokkos::parallel_for( "Fill_particle_pos", particle_count,
      KOKKOS_LAMBDA( uint32_t ip )
    {
      ppos( ip, 0 ) = tracers( ip, PX );
      ppos( ip, 1 ) = tracers( ip, PY );
      ppos( ip, 2 ) = tracers( ip, PZ );
      pvel( ip, 0 ) = tracers( ip, VX );
      pvel( ip, 1 ) = tracers( ip, VY );
      pvel( ip, 2 ) = tracers( ip, VZ );
    });
    auto ppos_host = Kokkos::create_mirror_view(ppos);
    auto pvel_host = Kokkos::create_mirror_view(pvel);
    Kokkos::deep_copy( ppos_host, ppos );
    Kokkos::deep_copy( pvel_host, pvel );

    // write the particle coordinates
    hdf5_writer->io_hdf5_writev(hdf5_writer->m_hdf5_file, "particle_coordinates", ppos_host.data(),
                   H5T_NATIVE_FLOAT, H5T_NATIVE_FLOAT, 2 /* rank = 2 */, dims,
                   count, start);

    hdf5_writer->io_hdf5_writev(hdf5_writer->m_hdf5_file, attribute_name, pvel_host.data(),
                   H5T_NATIVE_FLOAT, H5T_NATIVE_FLOAT, 2 /* rank = 2 */, dims,
                   count, start);
  
    fprintf(fd, "  </Domain>\n");
    fprintf(fd, "</Xdmf>\n");
    hdf5_writer->close();
  }
}

}// namespace dyablo
}// namespace muscl_block

FACTORY_REGISTER( dyablo::muscl_block::IOManagerFactory, dyablo::muscl_block::IOManager_hdf5, "IOManager_hdf5" );

