#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string.h>

#include <fstencil/stencil.h>

#if defined(_WIN32)
    #include <windows.h>
#elif defined(__linux__)
    #include <pthread.h>
    #include <sched.h>
    #include <unistd.h>
#endif

void set_affinity_to_pcores(int nbPCores)
{
#if defined(_WIN32)

    SYSTEM_INFO sysinfo;
    GetSystemInfo(&sysinfo);
    DWORD_PTR mask = 0;

    // Exemple : P-cores = premiers cœurs logiques
    int maxCores = static_cast<int>(sysinfo.dwNumberOfProcessors);
    if (nbPCores <= 0 || nbPCores > maxCores)
        nbPCores = maxCores / 2; // hypothèse : moitié de P-cores

    for (int i = 0; i < nbPCores; ++i)
        mask |= (1ULL << i);

    HANDLE hProc = GetCurrentProcess();
    if (!SetProcessAffinityMask(hProc, mask)) {
        std::cerr << "[affinity] Erreur SetProcessAffinityMask: "
                  << GetLastError() << "\n";
    } else {
        std::cout << "[affinity] Processus fixe sur " << nbPCores
                  << " P-cores (mask=0x" << std::hex << mask << std::dec << ")\n";
    }

#elif defined(__linux__)

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);

    long maxCores = sysconf(_SC_NPROCESSORS_ONLN);
    if (nbPCores <= 0 || nbPCores > maxCores)
        nbPCores = maxCores / 2; // idem : moitié de cœurs supposés P-cores

    for (int i = 0; i < nbPCores; ++i)
        CPU_SET(i, &cpuset);

    pid_t pid = getpid();
    if (sched_setaffinity(pid, sizeof(cpu_set_t), &cpuset) != 0) {
        perror("[affinity] sched_setaffinity");
    } else {
        std::cout << "[affinity] Processus fixe sur " << nbPCores
                  << " P-cores (0-" << (nbPCores - 1) << ")\n";
    }

#else
    std::cerr << "[affinity] Non pris en charge sur cette plateforme.\n";
#endif
}

void stencil_reference(const int nx, const int ny, const int width, const int height,
    double* image, double* tmp_image)
{
    for (int i = 0; i < nx; ++i) 
    {
        for (int j = 0; j < ny; ++j) 
        {
            tmp_image[j * width + i] = image[j * width + i] * 3.0 / 5.0;
            if (i > 0)
                tmp_image[j * width + i] += image[j * width + (i - 1)] * 0.5 / 5.0;
            if (i < nx - 1)
                tmp_image[j * width + i] += image[j * width + (i + 1)] * 0.5 / 5.0;
            if (j > 0)
                tmp_image[j * width + i] += image[(j - 1) * width + i] * 0.5 / 5.0;
            if (j < ny - 1)
                tmp_image[j * width + i] += image[(j + 1) * width + i] * 0.5 / 5.0;
        }
    }
}

void output_image(const char* file_name, const int nx, const int ny,
    const int width, const int height, double* image)
{
    FILE* fp = std::fopen(file_name, "wb");
    if (!fp) 
    {
        std::perror("Error opening output file");
        std::exit(EXIT_FAILURE);
    }

    std::fprintf(fp, "P5 %d %d 255\n", nx, ny);

    double maximum = 0.0;
    for (int j = 0; j < ny; ++j)
    {
        for (int i = 0; i < nx; ++i)
        {
            if (image[j * width + i] > maximum)
                maximum = image[j * width + i];
        }
    }

    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            std::fputc((char)(255.0 * image[j * width + i] / maximum), fp);

    std::fclose(fp);
}
