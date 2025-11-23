#include <bits/stdc++.h>
#include <mpi.h>
using namespace std;
using namespace chrono;

constexpr int TAG_TOKEN = 0;

// Timestamp string
string now_str() {
    auto t = system_clock::now();
    time_t tt = system_clock::to_time_t(t);
    struct tm tm{}; localtime_r(&tt, &tm);
    char b[64]; strftime(b, sizeof(b), "%F %T", &tm);
    long ms = duration_cast<milliseconds>(t.time_since_epoch()).count() % 1000;
    char out[96]; snprintf(out, sizeof(out), "%s.%03ld", b, ms);
    return string(out);
}

// Logger
struct Logger {
    ofstream ofs;
    mutex m;
    void open(int id) {
        ofs.open("log_proc_" + to_string(id) + ".txt");
        if (!ofs.is_open()) { cerr << "Cannot open log\n"; exit(1); }
    }
    void write(const string &s) {
        lock_guard<mutex> lk(m);
        ofs << "[" << now_str() << "] " << s << "\n";
        ofs.flush();
    }
    void close() {
        lock_guard<mutex> lk(m);
        if (ofs.is_open()) ofs.close();
    }
};

// Node / process state
struct Node {
    int id = 0;
    int n = 0;
    int k = 0;
    double alpha = 0.5, beta = 1.0;
    mt19937_64 rng;
    Logger logger;
    atomic<long long> messages_sent{0};
    long long total_wait_ms = 0;
    vector<long long> cs_times;
};

// exponential random ms
int rand_exp_ms(Node &N, double mean_sec) {
    if (!(mean_sec > 0.0)) mean_sec = 0.001;
    exponential_distribution<double> d(1.0 / mean_sec);
    double v = d(N.rng);
    return max(1, int(v * 1000.0));
}

int main(int argc, char **argv) {

    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);

    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
        if (rank == 0) cerr << "Usage: ./tokenring inp-params.txt\n";
        MPI_Finalize();
        return 1;
    }

    int n = 0, k = 0;
    double alpha = 0, beta = 0;

    if (rank == 0) {
        ifstream fin(argv[1]);
        if (!fin.is_open()) {
            cerr << "Cannot open parameter file\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fin >> n >> k >> alpha >> beta;
        fin.close();
        if (n != size) {
            cerr << "n must match MPI process count\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&alpha, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&beta, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    Node N;
    N.id = rank + 1;
    N.n = n;
    N.k = k;
    N.alpha = alpha;
    N.beta = beta;
    N.cs_times.assign(k, 0);

    uint64_t seed = (uint64_t)chrono::high_resolution_clock::now().time_since_epoch().count();
    seed ^= (uint64_t)(rank + 1) * 0x9e3779b97f4a7c15ULL;
    N.rng.seed(seed);

    N.logger.open(N.id);
    N.logger.write("Starting: n=" + to_string(n) +
                   " k=" + to_string(k) +
                   " alpha=" + to_string(alpha) +
                   " beta=" + to_string(beta));

    // Track simulation time per process
    double sim_start = MPI_Wtime();
    double sim_end = 0;

    int left = (rank - 1 + n) % n;
    int right = (rank + 1) % n;

    bool has_token = false;
    long long token_remaining = 0;

    if (rank == 0) {
        token_remaining = (long long)n * (long long)k;
        has_token = true;
        N.logger.write("Rank 0 initializes token=" + to_string(token_remaining));
    }

    int local_needed = k;
    bool requesting = false;

    MPI_Status st;

    for (int iter = 0; iter < k; ++iter) {

        int out_ms = rand_exp_ms(N, N.alpha);
        N.logger.write("Local work " + to_string(out_ms) + "ms (iter " + to_string(iter + 1) + ")");
        this_thread::sleep_for(milliseconds(out_ms));

        requesting = true;
        auto wait_start = steady_clock::now();

        while (true) {
            if (!has_token) {
                long long buf = 0;
                MPI_Recv(&buf, 1, MPI_LONG_LONG, left, TAG_TOKEN, MPI_COMM_WORLD, &st);
                has_token = true;
                token_remaining = buf;
                N.logger.write("Received token rem=" + to_string(token_remaining));
            }

            if (token_remaining <= 0) {
                long long out = token_remaining;
                MPI_Send(&out, 1, MPI_LONG_LONG, right, TAG_TOKEN, MPI_COMM_WORLD);
                N.messages_sent++;
                has_token = false;
                break;
            }

            if (requesting && local_needed > 0) {
                auto wait_end = steady_clock::now();
                long long waited = duration_cast<milliseconds>(wait_end - wait_start).count();
                N.total_wait_ms += waited;

                N.logger.write("Entering CS waited=" + to_string(waited) + "ms");
                int in_ms = rand_exp_ms(N, N.beta);
                this_thread::sleep_for(milliseconds(in_ms));
                N.cs_times[iter] = in_ms;
                N.logger.write("Leaving CS took=" + to_string(in_ms) + "ms");

                token_remaining--;
                local_needed--;
                requesting = false;

                long long out = token_remaining;
                MPI_Send(&out, 1, MPI_LONG_LONG, right, TAG_TOKEN, MPI_COMM_WORLD);
                N.messages_sent++;
                has_token = false;
                break;
            } else {
                long long out = token_remaining;
                MPI_Send(&out, 1, MPI_LONG_LONG, right, TAG_TOKEN, MPI_COMM_WORLD);
                N.messages_sent++;
                has_token = false;
            }
        }

        if (token_remaining <= 0) break;
    }

    sim_end = MPI_Wtime();        // end time for this process
    double sim_local_duration = sim_end - sim_start;

    long long my_msgs = N.messages_sent.load();
    long long my_wait = N.total_wait_ms;
    long long total_msgs = 0, total_wait = 0;

    MPI_Reduce(&my_msgs, &total_msgs, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_wait, &total_wait, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    // Gather CS times
    vector<long long> fullmat;
    if (rank == 0) fullmat.resize(n * k);

    MPI_Gather(
        N.cs_times.data(), k, MPI_LONG_LONG,
        rank == 0 ? fullmat.data() : nullptr,
        k, MPI_LONG_LONG,
        0, MPI_COMM_WORLD
    );

    N.logger.write("Finished, closing logs.");
    N.logger.close();

    // NOW FIXED: GLOBAL SIMULATION TIME
    double global_start = 0, global_end = 0;
    MPI_Reduce(&sim_start, &global_start, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&sim_end, &global_end, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {

        double total_simulation_time = global_end - global_start;   // seconds

        long long sum_cs_ms = 0;
        for (auto &v : fullmat) sum_cs_ms += v;
        double sum_cs_sec = sum_cs_ms / 1000.0;

        double avg_msgs = double(total_msgs) / double(n);
        double avg_wait = double(total_wait) / double(n * k);
        double cs_util_percent = (sum_cs_sec / total_simulation_time) * 100.0;

        cout << "\n=== Token Ring Summary ===\n";
        cout << "Average messages per process: " << avg_msgs << "\n";
        cout << "Average wait per CS (ms):     " << avg_wait << "\n";
        cout << "Total simulation time (sec):  " << total_simulation_time << "\n";
        cout << "Total CS time (sec):          " << sum_cs_sec << "\n";
        cout << "Average CS Utilization (%):   " << fixed << setprecision(3)
             << cs_util_percent << "%\n";

        // CSV output stored silently (no terminal dump)
        ofstream fout("cs_utilization.csv");
        fout << "process";
        for (int j = 1; j <= k; ++j) fout << ",cs" << j;
        fout << "\n";
        for (int i = 0; i < n; ++i) {
            fout << (i + 1);
            for (int j = 0; j < k; ++j)
                fout << "," << fullmat[i * k + j];
            fout << "\n";
        }
        fout.close();
        cout << "\nCS utilization matrix saved to cs_utilization.csv\n";
    }

    MPI_Finalize();
    return 0;
}
