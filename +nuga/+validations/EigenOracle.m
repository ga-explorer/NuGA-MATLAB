classdef EigenOracle
    %EIGENORACLE Eigenvalues seeded by LAPACK, clustered and refined in DD (port of harness.EigenOracle).
    %   The seeds (eig of the rounded matrix) are independent of the library under test. A
    %   cluster at exactly +-1 is snapped and verified by rank; other eigenvalues are refined by
    %   Newton's method on det(A - zI) with p'/p = -tr((A - zI)^-1); multiplicities and
    %   eigenspaces come from complete-pivot rank and nullspace computations in DD.

    properties (Constant)
        CLUSTER_TOLERANCE = 1e-5
        REAL_TOLERANCE = 1e-6
    end

    methods (Static)
        function result = analyze(a)
            %ANALYZE 1 x k cell of nuga.validations.EigenTruth for the DDMatrix a (Im(lambda) >= 0 only).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = a.Rows;
            result = {};
            if n == 0
                return;
            end
            ctol = nuga.validations.EigenOracle.CLUSTER_TOLERANCE;
            rtol = nuga.validations.EigenOracle.REAL_TOLERANCE;
            seeds = eig(a.toReal());
            [~, order] = sortrows([real(seeds), imag(seeds)]);
            seeds = seeds(order);
            clusters = {};
            for s = 1:numel(seeds)
                z = complex(seeds(s));
                found = 0;
                for c = 1:numel(clusters)
                    if abs(nuga.validations.Harness.mean(clusters{c}) - z) <= ctol * max(1.0, abs(z))
                        found = c;
                        break;
                    end
                end
                if found == 0
                    clusters{end + 1} = z; %#ok<AGROW>
                else
                    clusters{found}(end + 1) = z;
                end
            end
            for ci = 1:numel(clusters)
                cluster = clusters{ci};
                c = nuga.validations.Harness.mean(cluster);
                m = numel(cluster);
                scale = max(1.0, abs(c));
                if imag(c) < -rtol * scale
                    continue;
                end
                isReal = abs(imag(c)) <= rtol * scale;
                ambiguous = false;
                if isReal
                    snapped = false;
                    lam = nuga.validations.DD.mpc(real(c));
                    for candidate = [1.0, -1.0]
                        if abs(real(c) - candidate) > rtol
                            continue;
                        end
                        rank = nuga.validations.ComplexDDAlgebra.rankAndNullspace( ...
                            nuga.validations.ComplexDDAlgebra.power( ...
                            nuga.validations.ComplexDDAlgebra.shifted(a, nuga.validations.DD.mpc(candidate)), m));
                        if n - rank >= 1
                            lam = nuga.validations.DD.mpc(candidate);
                            snapped = true;
                        end
                    end
                    if ~snapped
                        lam = nuga.validations.EigenOracle.refine(a, nuga.validations.DD.mpc(real(c)), m, true);
                        ambiguous = m > 1;
                    end
                else
                    lam = nuga.validations.EigenOracle.refine(a, nuga.validations.DD.fromComplex(c), m, false);
                    ambiguous = m > 1;
                    if ~(double(imag(lam)) > 0.0)
                        ambiguous = true;
                        lam = real(lam) + 1i * abs(imag(lam));
                    end
                end
                shifted = nuga.validations.ComplexDDAlgebra.shifted(a, lam);
                [rank1, null1, amb1] = nuga.validations.ComplexDDAlgebra.rankAndNullspace(shifted);
                [rankM, nullM, ambM] = nuga.validations.ComplexDDAlgebra.rankAndNullspace( ...
                    nuga.validations.ComplexDDAlgebra.power(shifted, m));
                geometric = n - rank1;
                algebraic = n - rankM;
                if algebraic ~= m || geometric < 1
                    ambiguous = true;
                end
                standard = nuga.validations.EigenOracle.realBasis(null1, isReal, n);
                generalized = nuga.validations.EigenOracle.realBasis(nullM, isReal, n);
                if isReal
                    factor = 1;
                else
                    factor = 2;
                end
                if standard.Columns ~= factor * geometric || generalized.Columns ~= factor * algebraic
                    ambiguous = true;
                end
                result{end + 1} = nuga.validations.EigenTruth(lam, isReal, algebraic, geometric, standard, ...
                    generalized, ambiguous || amb1 || ambM); %#ok<AGROW>
            end
        end

        function z = refine(a, z0, multiplicity, isReal)
            %REFINE Newton steps z += m / tr((A - zI)^-1) (real steps when isReal), at most 60.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            z = z0;
            for it = 1:60
                [singular, trace] = nuga.validations.ComplexDDAlgebra.traceOfInverse( ...
                    nuga.validations.ComplexDDAlgebra.shifted(a, z));
                if singular || logical(trace == 0)
                    break;
                end
                step = nuga.validations.DD.dd(multiplicity) / trace;
                if isReal
                    step = real(step);
                end
                z = z + step;
                if ~nuga.validations.DD.isFinite(real(z)) || ~nuga.validations.DD.isFinite(imag(z))
                    z = z0;
                    return;
                end
                if nuga.validations.DD.absDouble(step) <= 1e-31 * max(1.0, nuga.validations.DD.absDouble(z))
                    break;
                end
            end
        end
    end

    methods (Static, Hidden)
        function b = realBasis(vectors, isReal, n)
            %REALBASIS Orthonormal real basis of the null vectors (columns): real parts, and imaginary parts for complex ones.
            if isempty(vectors) || size(vectors, 2) == 0
                b = nuga.validations.DDMatrix(n, 0);
                return;
            end
            if isReal
                cols = real(vectors);
            else
                cols = reshape([real(vectors); imag(vectors)], n, []);
            end
            b = nuga.validations.DDMatrix.wrap(cols, n, size(vectors, 2) * (1 + ~isReal)).orthonormalize();
        end
    end
end
