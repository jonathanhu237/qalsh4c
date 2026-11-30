#include <qalsh/qalsh.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

void Check(bool b, std::source_location location = std::source_location::current()) {
    if (!b) throw std::runtime_error("distance regression failed at line " + std::to_string(location.line()));
}

// A search engine over the given points and a one-table index with the given projection vector.
qalsh::SearchEngine Engine(const std::vector<std::vector<float>>& points, std::vector<float> projection_vector,
                           qalsh::Metric metric = qalsh::Metric::l2) {
    qalsh::IndexConfig config;
    config.metric = metric;
    config.num_points = static_cast<std::uint32_t>(points.size());
    config.num_dimensions = static_cast<std::uint32_t>(projection_vector.size());
    config.qalsh.num_hash_tables = 1;
    config.qalsh.collision_threshold = 1;
    config.qalsh.bucket_width = 2.5F;
    config.projection_vectors = std::move(projection_vector);
    const qalsh::PointAccessor accessor = [&points](qalsh::PointId id) -> qalsh::PointView { return points.at(id); };
    return qalsh::SearchEngine(qalsh::InMemoryIndex::Build(config, accessor), accessor);
}

int main() {
    const qalsh::DefaultQalshStrategy strategy;
    // Distances whose squares do not fit in float32 are still exact.
    for (float value : {1e-30F, 1e-22F, 1e20F}) {
        const std::vector<std::vector<float>> points{{value}};
        const auto result = Engine(points, {1}).search(std::vector<float>{0}, 1, strategy);
        Check(result.complete && result.neighbors.size() == 1 && result.neighbors[0].distance == value);
    }
    // width*radius may overflow float even when width*radius/2 fits.
    const float far = 2e38F;
    {
        const std::vector<std::vector<float>> points{{far}};
        const auto result = Engine(points, {1}).search(std::vector<float>{0}, 1, strategy);
        Check(result.complete && result.neighbors.size() == 1 && result.neighbors[0].distance == far);
    }

    // All points project to zero, so every point is a candidate in the first round, in increasing id.
    const float maximum = std::numeric_limits<float>::max();
    const std::vector<float> query{-maximum, 0};
    for (auto norm : {qalsh::Metric::l1, qalsh::Metric::l2}) {
        // Without a bound, a distance above the float32 range is an error.
        {
            const std::vector<std::vector<float>> points{{maximum, 0}};
            const auto engine = Engine(points, {0, 1}, norm);
            bool threw = false;
            try {
                (void)engine.search(query, 1, strategy);
            } catch (const std::overflow_error&) {
                threw = true;
            }
            Check(threw);
        }
        // With the bound of the first neighbor, at distance maximum, the same candidate is rejected instead.
        {
            const std::vector<std::vector<float>> points{{0, 0}, {maximum, 0}};
            const auto result = Engine(points, {0, 1}, norm).search(query, 1, strategy);
            Check(result.neighbors.size() == 1 && result.neighbors[0].point_id == 0 &&
                  result.neighbors[0].distance == maximum && result.evaluated_candidates == 2);
        }
    }

    // The bfloat16 filter must not reject the nearest neighbor when the squared coordinate gaps underflow to float
    // subnormals: there each square of q = 1.25 * 2^-75 rounds up to 2^-149, so the float lower bound of target 1
    // (8 q^2 exactly) exceeds the squared distance of target 0 (8.41 q^2) and the filter would keep target 0.
    {
        const float q = std::ldexp(1.25F, -75);
        const std::vector<float> tiny_query(8, q);
        std::vector<float> farther(8, q);
        farther[7] = 3.9F * q;
        const std::vector<std::vector<float>> points{farther, std::vector<float>(8, 0.0F)};
        const qalsh::PointAccessor accessor = [&points](qalsh::PointId id) -> qalsh::PointView { return points[id]; };
        qalsh::IndexConfig config;
        config.metric = qalsh::Metric::l2;
        config.num_points = 2;
        config.num_dimensions = 8;
        config.qalsh.num_hash_tables = 17;
        config.qalsh.collision_threshold = 12;
        config.qalsh.bucket_width = 2.7191119F;
        config.qalsh.initial_radius = std::numeric_limits<float>::denorm_min();
        config.point_projections = true;
        // Every table projects on the first coordinate, so the run does not depend on a random generator.
        config.projection_vectors.assign(17 * 8, 0.0F);
        for (std::size_t table = 0; table < 17; ++table) config.projection_vectors[table * 8] = 1.0F;
        qalsh::DefaultQalshStrategy continuous(12);
        continuous.set_candidate_budget(std::nullopt);
        continuous.set_continuous_stop(true);
        continuous.set_continuous_ratio(2.0F * std::sqrt(2.0F));
        for (auto order : {qalsh::SearchOptions::ScanOrder::projection_distance,
                           qalsh::SearchOptions::ScanOrder::projection_distance_reference}) {
            qalsh::SearchOptions options;
            options.scan_order = order;
            for (bool filter : {false, true}) {
                config.compressed_filter = filter;
                const qalsh::SearchEngine engine(qalsh::InMemoryIndex::Build(config, accessor), accessor, options);
                const auto result = engine.search(tiny_query, 1, continuous);
                Check(result.neighbors.size() == 1 && result.neighbors[0].point_id == 1);
            }
        }
    }
}
