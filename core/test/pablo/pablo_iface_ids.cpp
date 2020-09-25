#if BITPIT_ENABLE_MPI == 1
#include <mpi.h>
#endif

#include "bitpit_PABLO.hpp"

/**
 * Run the example.
 */
void run2D()
{

  // int nProcs;
  int rank;
#if BITPIT_ENABLE_MPI == 1
  // MPI_Comm_size(MPI_COMM_WORLD, &nProcs);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#else
  // nProcs = 1;
  rank = 0;
#endif

  /**<Instantation of a 2D pablo uniform object.*/
  bitpit::PabloUniform amr_mesh(2);

  // Octree depth = 2
  amr_mesh.adaptGlobalRefine();
  amr_mesh.adaptGlobalRefine();

#if BITPIT_ENABLE_MPI == 1
  /**<(Load)Balance the octree over the processes.*/
  amr_mesh.loadBalance();
#endif

  amr_mesh.updateConnectivity();

  int iOct_inside    = 6;
  bitpit::darray3 c0 = amr_mesh.getCenter(iOct_inside);
  std::cout << "Cell center : " << c0 << std::endl;

  auto compare = [](double a, double b) {
    if (a == b)
      return 0;
    if (a < b)
      return -1;
    if (a > b)
      return 1;
  };

  int iface_from_pos[3][3] = {};

  auto neighbor_stat = [&](int codim, int iface) {
    bitpit::u32vector neighbors;
    bitpit::bvector is_ghost;
    amr_mesh.findNeighbours(iOct_inside, iface, codim, neighbors, is_ghost);
    bitpit::darray3 c = amr_mesh.getCenter(neighbors[0]);
    std::cout << " codim " << codim << " iface " << iface << " center : " << c
              << std::endl;
    std::cout << compare(c[0], c0[0]) << " " << compare(c[1], c0[1]) << " " << std::endl;
    iface_from_pos[compare(c[1], c0[1]) + 1][compare(c[0], c0[0]) + 1] = iface + 1 /*  */;
  };

  int codim = 1;
  for (int iface = 0; iface < 4; iface++)
  {
    neighbor_stat(codim, iface);
  }
  codim = 2;
  for (int iface = 0; iface < 4; iface++)
  {
    neighbor_stat(codim, iface);
  }
  // codim = 3;
  // for (int iface = 0; iface < 8; iface++)
  // {
  //   neighbor_stat(codim, iface);
  // }

  std::cout << "iface_from_pos = {" << std::endl;
  std::cout << "{" << std::endl;
  for (int iy = 0; iy < 3; iy++)
  {
    std::cout << "{ ";
    for (int ix = 0; ix < 3; ix++)
    {
      std::cout << iface_from_pos[iy][ix] << " ";
    }
    std::cout << "}" << std::endl;
  }
  std::cout << "}" << std::endl;

  // amr_mesh->findNeighbors()

} // end run

void run3D()
{

  // int nProcs;
  int rank;
#if BITPIT_ENABLE_MPI == 1
  // MPI_Comm_size(MPI_COMM_WORLD, &nProcs);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#else
  // nProcs = 1;
  rank = 0;
#endif

  /**<Instantation of a 2D pablo uniform object.*/
  bitpit::PabloUniform amr_mesh(3);

  // Octree depth = 2
  amr_mesh.adaptGlobalRefine();
  amr_mesh.adaptGlobalRefine();

#if BITPIT_ENABLE_MPI == 1
  /**<(Load)Balance the octree over the processes.*/
  amr_mesh.loadBalance();
#endif

  amr_mesh.updateConnectivity();

  int iOct_inside    = 14;
  bitpit::darray3 c0 = amr_mesh.getCenter(iOct_inside);
  std::cout << "Cell center : " << c0 << std::endl;

  auto compare = [](double a, double b) {
    if (a == b)
      return 0;
    if (a < b)
      return -1;
    if (a > b)
      return 1;
  };

  int iface_from_pos[3][3][3] = {};

  auto neighbor_stat = [&](int codim, int iface) {
    bitpit::u32vector neighbors;
    bitpit::bvector is_ghost;
    amr_mesh.findNeighbours(iOct_inside, iface, codim, neighbors, is_ghost);
    bitpit::darray3 c = amr_mesh.getCenter(neighbors[0]);
    std::cout << " codim " << codim << " iface " << iface << " center : " << c
              << std::endl;
    std::cout << compare(c[0], c0[0]) << " " << compare(c[1], c0[1]) << " "
              << compare(c[2], c0[2]) << " " << std::endl;
    iface_from_pos[compare(c[2], c0[2]) + 1][compare(c[1], c0[1]) + 1]
                  [compare(c[0], c0[0]) + 1] = iface + 1 /*  */;
  };

  int codim = 1;
  for (int iface = 0; iface < 6; iface++)
  {
    neighbor_stat(codim, iface);
  }
  codim = 2;
  for (int iface = 0; iface < 12; iface++)
  {
    neighbor_stat(codim, iface);
  }
  codim = 3;
  for (int iface = 0; iface < 8; iface++)
  {
    neighbor_stat(codim, iface);
  }

  std::cout << "iface_from_pos = {" << std::endl;
  for (int iz = 0; iz < 3; iz++)
  {
    std::cout << "{" << std::endl;
    for (int iy = 0; iy < 3; iy++)
    {
      std::cout << "{ ";
      for (int ix = 0; ix < 3; ix++)
      {
        std::cout << iface_from_pos[iz][iy][ix] << " ";
      }
      std::cout << "}" << std::endl;
    }
    std::cout << "}" << std::endl;
  }
  std::cout << "}" << std::endl;

  // amr_mesh->findNeighbors()

} // end run

/*!
 * Main program.
 */
int main(int argc, char *argv[])
{
#if BITPIT_ENABLE_MPI == 1
  MPI_Init(&argc, &argv);
#else
  BITPIT_UNUSED(argc);
  BITPIT_UNUSED(argv);
#endif

  int nProcs;
  int rank;
#if BITPIT_ENABLE_MPI == 1
  MPI_Comm_size(MPI_COMM_WORLD, &nProcs);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#else
  nProcs = 1;
  rank   = 0;
#endif

  // Initialize the logger
  bitpit::log::manager().initialize(bitpit::log::SEPARATE, false, nProcs, rank);
  bitpit::log::cout() << fileVerbosity(bitpit::log::NORMAL);
  bitpit::log::cout() << consoleVerbosity(bitpit::log::QUIET);

  // Run the example
  try
  {
    run2D();
    run3D();
  }
  catch (const std::exception &exception)
  {
    bitpit::log::cout() << exception.what();
    exit(1);
  }

#if BITPIT_ENABLE_MPI == 1
  MPI_Finalize();
#endif
}
