classdef GrassmannSpaceTest < matlab.unittest.TestCase
    %GRASSMANNSPACETEST nuga.GrassmannSpace and its mixins against NuGApy (tools/reference/gen_grassmann_space.py).
    %   Lane-order kernels agree bit for bit, LAPACK-based results to ~1e-12 relative.
    %   Non-unique results (eigenspace and fitted bases, Schur vectors) are compared
    %   through projectors, weighted Plucker coordinates or the maps they represent.
    %   Defective spectra (Jordan blocks) are ill-conditioned: their eigenvalues are
    %   compared to 1e-6, and their Schur block structure is not compared.
    %   Tests that need GrassmannSubspace / GrassmannSimilitude / GrassmannBivector are
    %   skipped (assumption failure) while those files do not exist.

    properties
        R       % reference data
        S       % nuga.GrassmannSpace.grassmann(4)
        Root    % NuGA-MATLAB folder
    end

    properties (Constant)
        DEFECTIVE = {'jordan', 'jordan3', 'shear_rot'}
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            tc.Root = fileparts(here);
            addpath(tc.Root);
            tc.R = load(fullfile(here, 'data_grassmann_space.mat'));
            tc.S = nuga.GrassmannSpace.grassmann(4);
        end
    end

    methods (Access = private)
        function near(tc, actual, expected, rel, msg)
            scale = max([1; abs(expected(:))]);
            tc.verifyEqual(size(actual), size(expected), [msg ' (size)']);
            if isequal(size(actual), size(expected))
                tc.verifyEqual(actual, expected, 'AbsTol', rel * scale, msg);
            end
        end

        function sameReflections(tc, normals, expected, isometry, msg)
            %SAMEREFLECTIONS The normals have the number of Python's normals, and their product is the isometry.
            %   The normals themselves are not unique: the choice can depend on rounding errors.
            tc.verifySize(normals, size(expected), [msg ' (size)']);
            product = eye(size(isometry, 1));
            for k = 1:size(normals, 2)
                v = normals(:, k);
                product = product - (product * v) * ((2.0 / (v.' * v)) * v.');
            end
            tc.verifyEqual(product, isometry, 'AbsTol', 1e-12, [msg ' (product)']);
        end

        function needs(tc, varargin)
            for k = 1:numel(varargin)
                f = fullfile(tc.Root, '+nuga', [varargin{k} '.m']);
                tc.assumeTrue(exist(f, 'file') == 2, sprintf('nuga.%s not written yet', varargin{k}));
            end
        end

        function names = cellNames(tc, field)
            v = tc.R.(field);
            if iscell(v)
                names = cellfun(@strtrim, v(:).', 'UniformOutput', false);
            else
                names = cellstr(v).';
            end
        end

        function tol = eigTol(tc, tag)
            if any(strcmp(tag, tc.DEFECTIVE))
                tol = 1e-6;
            else
                tol = 1e-10;
            end
        end
    end

    methods (Static, Access = private)
        function P = projector(B)
            P = B * B.';
        end

        function [vals, order] = sortedEigenvalues(vals)
            vals = vals(:);
            [~, order] = sortrows([real(vals), imag(vals)]);
            vals = vals(order);
        end

        function p = plucker(sub)
            B = sub.BasisMatrix;
            [n, k] = size(B);
            if k == 0
                p = sub.Weight;
                return;
            end
            rows = nchoosek(1:n, k);
            p = zeros(size(rows, 1), 1);
            for r = 1:size(rows, 1)
                p(r) = sub.Weight * det(B(rows(r, :), :));
            end
        end
    end

    methods (Test)
        % ------------------------------------------------ no sibling class needed

        function constructionAndConstants(tc)
            s = tc.S;
            tc.verifyEqual(s.Dimensions, 4);
            tc.verifyEqual(s.MetricRank, 4);
            tc.verifyTrue(s.IsPseudoEuclidean && s.IsEuclidean && s.IsDefinite && s.IsPositiveDefinite && s.IsDiagonal && s.IsCanonical);
            tc.verifyFalse(s.IsDegenerate || s.IsNegativeDefinite || s.IsNonEuclidean || s.IsMinkowski ...
                || s.IsGalilean);
            tc.verifyEqual(s.MetricEntryScale, 1.0);
            tc.verifyTrue(s.isValid());
            tc.verifyEqual(s.toString(), tc.R.mq_repr);
            tc.verifyEqual(s.MetricCheckTolerance, tc.R.mq_mct);
            tc.verifyEqual(nuga.GrassmannSpace.grassmann(300).MetricCheckTolerance, tc.R.mq_mct300);
            tc.verifyEqual(nuga.GrassmannSpace.grassmann(3, 1e-11).Tolerances.Zero, tc.R.mq_mct_t);
            t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(7);
            tc.verifyEqual(nuga.GrassmannSpace.grassmann(3, t).Tolerances.Dimensions, 3);
            tc.verifyTrue(s == nuga.GrassmannSpace.grassmann(4));
            tc.verifyFalse(s ~= nuga.GrassmannSpace.grassmann(4));
            tc.verifyFalse(s == nuga.GrassmannSpace.grassmann(3));
            tc.verifyTrue(s.isSameMetric(nuga.GrassmannSpace.grassmann(4)));
            tc.verifyFalse(s.isSameMetric(42));
            tc.verifyError(@() nuga.GrassmannSpace(0, t), 'nuga:ValueError');
        end

        function metricQueries(tc)
            s = tc.S;
            r = tc.R;
            tc.verifyEqual(s.getMetricMatrix(), eye(4));
            tc.verifyEqual(s.getMetricMatrixInverse(), eye(4));
            tc.verifyEqual(s.getMetricMatrixDiagonal(), ones(4, 1));
            tc.verifyEqual(s.getMetricWeightedVector(r.u.'), r.u);
            tc.verifyEqual(s.getMetricWeightedColumnVectors(r.gB), r.gB);
            tc.verifyEqual([s.metricMatrixItem(2, 2), s.metricMatrixItem(1, 3)], [1 0]);
            % lane-order dot products: bit for bit
            tc.verifyEqual(s.innerProduct(r.u, r.v), r.mq_inner);
            tc.verifyEqual(s.normSquared(r.u), r.mq_normsq);
            tc.verifyEqual(s.distanceSquared(r.u, r.v), r.mq_dist2);
            tc.verifyEqual(s.distance(r.u, r.v), r.mq_dist);
            tc.verifyEqual(s.norm(r.u), r.mq_norm);
            tc.verifyEqual(s.isNullVector(r.u), logical(r.mq_null_u));
            tc.verifyEqual(s.isNullVector(r.tiny), logical(r.mq_null_tiny));
            ipw = arrayfun(@(k) nuga.GrassmannSpace.grassmann(k).inversePseudoscalarWeight(), 1:8);
            tc.verifyEqual(ipw(:), r.mq_ipw);
            tc.verifyEqual(s.basisVector(3), [0; 0; 1; 0]);
            tc.verifyEqual(s.basisColumnVectors(1, 3), r.mq_bcv);
            tc.verifyEqual(s.basisColumnVectors([1 3]), r.mq_bcv);
            tc.verifyEqual(size(s.basisColumnVectors()), [4 0]);
            tc.verifyError(@() s.basisVector(5), 'nuga:IndexError');
            tc.verifyError(@() s.basisColumnVectors(0, 2), 'nuga:IndexError');
            tc.verifyError(@() s.innerProduct([1 2 3], [1 2 3]), 'nuga:ValueError');
        end

        function gramTests(tc)
            s = tc.S;
            r = tc.R;
            tc.verifyEqual(s.getMetricGramMatrix(r.gB), r.g_gram_B);     % lane order: bit for bit
            tc.verifyEqual(s.getMetricGramMatrix(zeros(4, 0)), zeros(0, 0));
            tc.near(s.getReciprocalFrame(r.gB), r.g_recip_B, 1e-12, 'reciprocal frame');
            tc.near(s.getReciprocalFrame(r.gBdef), r.g_recip_Bdef, 1e-9, 'reciprocal frame (rank deficient)');
            names = tc.cellNames('g_names');
            for k = 1:numel(names)
                m = r.(names{k});
                got = [s.checkColumnGrassmannGram(m, false), s.checkColumnGrassmannGram(m, true)];
                tc.verifyEqual(double(got), r.g_check(k, :), ['checkColumnGrassmannGram ' names{k}]);
                got = [s.isOrthonormal(m), s.isPseudoOrthonormal(m)];
                tc.verifyEqual(double(got), r.g_orth(k, :), ['isOrthonormal ' names{k}]);
                tc.verifyEqual(s.isMetricOrthonormal(m), logical(r.g_orth(k, 1)));
                tc.verifyEqual(s.isMetricPseudoOrthonormal(m), logical(r.g_orth(k, 2)));
            end
            tc.verifyEqual(double(s.isOrthonormal(eye(3))), r.g_orth_wrongrows);
        end

        function isometryTests(tc)
            s = tc.S;
            r = tc.R;
            names = tc.cellNames('i_names');
            for k = 1:numel(names)
                m = r.(names{k});
                row = r.i_table(k, :);
                id = names{k};
                tc.verifyEqual(s.isIsometry(m), logical(row(1)), ['isIsometry ' id]);
                tc.verifyEqual(s.isMetricIsometry(m), logical(row(1)));
                tc.verifyEqual(s.isIsometryMap(m), logical(row(1)));
                tc.verifyEqual(s.isAntiIsometry(m), logical(row(2)), ['isAntiIsometry ' id]);
                tc.verifyEqual(s.isAntiIsometryMap(m), logical(row(2)));
                tc.verifyEqual(s.gramMatchesGrassmann(m, 1.0), logical(row(3)), ['gram +1 ' id]);
                tc.verifyEqual(s.gramMatchesGrassmann(m, -1.0), logical(row(4)), ['gram -1 ' id]);
                [tf, sigma] = s.isSimilarity(m);
                tc.verifyEqual(tf, logical(row(5)), ['isSimilarity ' id]);
                tc.near(sigma, row(6), 1e-13, ['sigma ' id]);
                [tf2, sigma2] = s.isSimilarityMap(m);
                tc.verifyEqual([tf2, sigma2], [tf, sigma]);
                [res, sig] = s.getSimilarityMapRatio(m);
                tc.near(res, row(7), 1e-13, ['residual ' id]);
                tc.near(sig, row(8), 1e-13, ['ratio sigma ' id]);
                tc.near(s.estimateSimilarityScaleSquared(m), row(9), 1e-13, ['s2 ' id]);
                tc.verifyEqual(s.estimateSimilarityScale(m), row(10), 'AbsTol', 1e-13 * max(1, abs(row(10))), ['s ' id]);
                tc.verifyEqual(s.isBivectorExp(m), logical(row(11)), ['isBivectorExp ' id]);
                tc.verifyEqual(s.isIsometryInExpImage(m), logical(row(12)), ['inExpImage ' id]);
            end
            tc.verifyEqual(double(s.isIsometry(eye(3))), r.i_shape);
            tc.verifyFalse(s.isIsometryInExpImage(eye(3)));
            tc.verifyError(@() s.getSimilarityMapRatio(eye(3)), 'nuga:ValueError');
            tc.verifyError(@() s.estimateSimilarityScaleSquared(eye(3)), 'nuga:ValueError');
        end

        function skewSymmetry(tc)
            s = tc.S;
            r = tc.R;
            got = [s.isSkewSymmetric(r.K4), s.isSkewSymmetric(r.Kp), s.isSkewSymmetric(r.Kbad), s.isSkewSymmetric(zeros(3))];
            tc.verifyEqual(double(got(:)), r.sk);
            tc.verifyEqual(s.isMetricSkewSymmetric(r.K4), logical(r.sk(1)));
            tc.verifyEqual(s.validateBivectorMatrix(r.K4), r.K4);
            tc.verifyError(@() s.validateBivectorMatrix(eye(3)), 'nuga:ValueError');
            tc.verifyError(@() s.validateBivectorMatrix(r.Kbad + diag([1 0 0 0])), 'nuga:ValueError');
        end

        function optimalFrames(tc)
            s = tc.S;
            r = tc.R;
            [aligned, Smap] = s.alignBases(r.Fa, r.Fb);
            tc.near(aligned, r.al_aligned, 1e-12, 'alignBases aligned');
            tc.near(Smap * r.Fa, r.al_S_Fa, 1e-12, 'alignBases S*Fa');
            tc.near(Smap.' * Smap, eye(4), 1e-13, 'alignBases S orthogonal');
            % Procrustes maps of k < n frames are unique on the frame span only
            tc.near(s.getOptimalFrameRotationMatrix(r.Fa, r.Fb) * r.Fa, r.fr_rot_Fa, 1e-12, 'rotation * Fa');
            tc.near(s.getOptimalFrameIsometryMatrix(r.Fa, r.Fb) * r.Fa, r.fr_iso_Fa, 1e-12, 'isometry * Fa');
            tc.near(s.getOptimalFrameRotationMatrix(r.Ga, r.Gb), r.fr_rot_full, 1e-12, 'rotation (full frames)');
            tc.near(s.getOptimalFrameIsometryMatrix(r.Ga, r.Gb), r.fr_iso_full, 1e-12, 'isometry (full frames)');
            tc.verifyEqual(s.getOptimalFrameRotationMatrix(r.Fa, r.Fa + 1e-12), r.fr_agree);
            tc.verifyTrue(s.framesAgree(r.Fa, r.Fa + 1e-12));
            tc.verifyError(@() s.validateFramePair(zeros(3, 2), zeros(4, 2)), 'nuga:ValueError');
            tc.verifyError(@() s.validateFramePair(zeros(4, 2), zeros(4, 1)), 'nuga:ValueError');
            tc.verifyError(@() s.getOptimalFrameIsometryMatrix(zeros(4, 2), zeros(4, 3)), 'nuga:ValueError');
        end

        function generatorsAndReflections(tc)
            s = tc.S;
            r = tc.R;
            tc.near(s.bivectorMatrixFromRotorMatrix(r.Rrot), r.bv_log, 1e-12, 'log of rotor');
            tc.near(nuga.GrassmannSpace.expOfProjectedGenerator(nuga.GrassmannSpace.projectGenerator(r.Krot), 1e-12), ...
                r.bv_expgen, 1e-13, 'exp of projected generator');
            tc.verifyEqual(nuga.GrassmannSpace.projectGenerator(r.iA4), r.bv_projgen);
            tc.sameReflections(nuga.GrassmannSpace.factorizeIsometryToNormals(r.Rrot), r.bv_normals, r.Rrot, 'normals of rotor');
            tc.sameReflections(nuga.GrassmannSpace.factorizeIsometryToNormals(r.gQ4), r.bv_normals_A, r.gQ4, 'normals of Q4');
            eta = [1; -1; 1; 1];
            tc.near(nuga.GrassmannSpace.factorizeIsometryToNormals(diag(eta), eta), r.bv_normals_eta, 0, 'normals (eta)');
            tc.verifyEqual(double(isempty(nuga.GrassmannSpace.factorizeIsometryToNormals(eye(4)))), r.bv_normals_I);
            tc.near(nuga.GrassmannSpace.factorizeIsometryIntoReflections(r.gQ4), r.bv_refl_list, 1e-12, 'reflection list');
            tc.verifyEqual(size(nuga.GrassmannSpace.factorizeIsometryIntoReflections(eye(4))), [4 0]);
        end

        function spectralHelpers(tc)
            r = tc.R;
            names = tc.cellNames('e_names');
            for k = 1:numel(names)
                tag = names{k};
                m = r.(['e_' tag]);
                n = size(m, 1);
                tol = tc.eigTol(tag);
                sp = nuga.GrassmannSpace.grassmann(n);
                spec = nuga.GrassmannSpace.analyzeSpectrum(m, sp.Tolerances);
                tc.near(spec.ANorm, r.(['s_' tag '_anorm']), 1e-14, ['ANorm ' tag]);
                tc.near(spec.TScale, r.(['s_' tag '_tscale']), 1e-10, ['TScale ' tag]);
                tc.verifyEqual(spec.ClusterCount, r.(['s_' tag '_count']), ['ClusterCount ' tag]);
                tc.verifyEqual(double(spec.IsBlockDiagonal), r.(['s_' tag '_blockdiag']), ['IsBlockDiagonal ' tag]);
                tc.near(spec.BaseTolerance, r.(['s_' tag '_basetol']), 1e-10, ['BaseTolerance ' tag]);
                tc.near(spec.T, spec.Q.' * m * spec.Q, 1e-13, ['Schur form ' tag]);
                ent = zeros(numel(spec.Entries), 4);
                for e = 1:numel(spec.Entries)
                    E = spec.Entries(e);
                    ent(e, :) = [E.Re, E.Im, E.Size, E.Start >= 1];
                end
                ent = sortrows(ent);
                expected = r.(['s_' tag '_entries']);
                if isempty(expected)
                    expected = zeros(0, 4);
                end
                if any(strcmp(tag, tc.DEFECTIVE))
                    % a defective pair may come out of LAPACK as one 2x2 block or as two
                    % 1x1 blocks (both end in the same cluster): compare the clusters only
                    tc.verifyEqual(sum(ent(:, 3)), n, ['entry sizes ' tag]);
                else
                    tc.near(ent, expected, tol, ['entries ' tag]);
                end

                % clusters, matched by sorting on (re, im)
                cl = cell(1, spec.ClusterCount);
                key = zeros(spec.ClusterCount, 2);
                for c = 1:spec.ClusterCount
                    cl{c} = nuga.GrassmannSpace.summarizeCluster(spec, c);
                    key(c, :) = [cl{c}.Re, cl{c}.Im];
                end
                [~, order] = sortrows(key);
                cl = cl(order);
                rows = r.(['s_' tag '_clusters']);
                for c = 1:numel(cl)
                    C = cl{c};
                    tc.verifyEqual(C.Multiplicity, rows(c, 1), sprintf('multiplicity %s %d', tag, c));
                    tc.near([C.Re, C.Im], rows(c, 2:3), tol, sprintf('cluster value %s %d', tag, c));
                    tc.verifyEqual(double(C.Reorderable), rows(c, 4), sprintf('reorderable %s %d', tag, c));
                    tc.near(nuga.GrassmannSpace.clusterSpread(spec, C), rows(c, 5), tol, sprintf('spread %s %d', tag, c));
                    gb = nuga.GrassmannSpace.generalizedEigenspaceBasis(spec.A, C.Re, C.Im, C.Multiplicity);
                    gP = r.(['s_' tag '_genP']);
                    tc.near(tc.projector(gb), gP(:, :, c), 1e-8, sprintf('generalized eigenspace %s %d', tag, c));
                    if C.Reorderable
                        [lead, t11] = nuga.GrassmannSpace.tryLeadingInvariantSubspace(spec, C);
                        tc.verifyFalse(isempty(lead));
                        lP = r.(['s_' tag '_leadP']);
                        tc.near(tc.projector(lead), lP(:, :, c), 1e-8, sprintf('leading invariant subspace %s %d', tag, c));
                        tc.near(lead.' * lead, eye(C.Multiplicity), 1e-13, 'leading basis orthonormal');
                        lEv = r.(['s_' tag '_leadEv']);
                        ev = tc.sortedEigenvalues(eig(t11));
                        tc.near([real(ev), imag(ev)], [real(lEv(1:numel(ev), c)), imag(lEv(1:numel(ev), c))], ...
                            max(tol, 1e-10), sprintf('leading block eigenvalues %s %d', tag, c));
                    end
                    if spec.IsBlockDiagonal
                        sP = r.(['s_' tag '_schurP']);
                        tc.near(tc.projector(nuga.GrassmannSpace.schurColumns(spec, C)), sP(:, :, c), 1e-10, ...
                            sprintf('Schur columns %s %d', tag, c));
                    end
                end
            end
            tc.verifyError(@() nuga.GrassmannSpace.analyzeSpectrum([1 NaN; 0 1], tc.S.Tolerances), 'nuga:ValueError');
        end

        function smallHelpers(tc)
            r = tc.R;
            B = nuga.GrassmannSpace.smallNullSpaceBasis(r.Pn, 1e-9);
            tc.verifyEqual(size(B, 2), r.sn_k);
            tc.near(tc.projector(B), r.sn_P, 1e-12, 'small null space');
            tc.near(nuga.GrassmannSpace.invarianceResidual(r.iA4, r.gQ3), r.ir_val, 1e-13, 'invariance residual');
            tc.near(nuga.GrassmannSpace.invarianceResidual(r.e_sym, r.gQ3), r.ir_val2, 1e-13, 'invariance residual 2');
            tc.verifyEqual(size(nuga.GrassmannSpace.smallNullSpaceBasis([1 0 0], 0.5)), [3 2]);
            tc.verifyEqual(nuga.GrassmannSpace.generalizedEigenspaceBasis(3 * eye(3), 3, 0, 3), eye(3));
        end

        % ------------------------------------------ need GrassmannSubspace and others

        function bladeFactories(tc)
            tc.needs('GrassmannSubspace');
            s = tc.S;
            r = tc.R;
            v = s.vector(r.u);
            tc.near(v.BasisMatrix, r.bf_vector_basis, 1e-15, 'vector basis');
            tc.near(v.Weight, r.bf_vector_w, 1e-15, 'vector weight');
            v = s.vector(r.u, 2.0);
            tc.near(v.BasisMatrix, r.bf_vectorw_basis, 1e-15, 'vector(v, w) basis');
            tc.near(v.Weight, r.bf_vectorw_w, 1e-15, 'vector(v, w) weight');
            tc.near(s.vector(r.u, 'Weight', 2.0).Weight, r.bf_vectorw_w, 1e-15, 'vector Weight pair');
            v = s.vector(1.0, 2.0);
            tc.near(v.BasisMatrix, r.bf_vecpad_basis, 1e-15, 'vector(x1, x2) basis');
            tc.near(v.Weight, r.bf_vecpad_w, 1e-15, 'vector(x1, x2) weight');
            tc.verifyEqual(s.vector(zeros(4, 1)).SubspaceDimensions, 0);
            tc.verifyEqual(s.vectorZero().Weight, 0.0);
            tc.verifyError(@() s.vector(1, 2, 3, 4, 5), 'nuga:RuntimeError');
            h = s.hyperplaneFromNormal(r.u, 0.7);
            tc.near(h.BasisMatrix, r.bf_hyper_basis, 1e-14, 'hyperplane basis');
            tc.near(h.Weight, r.bf_hyper_w, 1e-14, 'hyperplane weight');
            h = s.hyperplaneFromEuclideanNormal(-abs(r.u), 0.7);
            tc.near(h.BasisMatrix, r.bf_hyperneg_basis, 1e-14, 'hyperplane basis (negative last)');
            tc.near(h.Weight, r.bf_hyperneg_w, 1e-14, 'hyperplane weight (negative last)');
            % blade terms: weighted Plucker coordinates are the invariant
            terms = struct('Indices', num2cell(r.bt2_keys, 2), 'Value', num2cell(r.bt2_vals));
            tc.near(tc.plucker(s.subspaceFromBladeTerms(terms)), r.bt2_plucker, 1e-13, 'blade terms grade 2');
            tc.near(tc.plucker(s.subspace(terms)), r.bt2_plucker, 1e-13, 'subspace(blade terms)');
            t1 = struct('Indices', {2, 4}, 'Value', {2.0, -1.0});
            tc.near(tc.plucker(s.subspaceFromBladeTerms(t1)), r.bt1_plucker, 1e-14, 'blade terms grade 1');
            tc.verifyEqual(s.subspaceFromBladeTerms(struct('Indices', {[]}, 'Value', {2.5})).Weight, r.bt0_w);
            tc.verifyEqual(s.subspaceFromBladeTerms(struct('Indices', {[1 2 3 4]}, 'Value', {-1.5})).Weight, r.bt4_w);
            tc.verifyEqual(s.subspaceFromBladeTerms(struct('Indices', {}, 'Value', {})).Weight, 0.0);
            tc.verifyError(@() s.subspaceFromBladeTerms(struct('Indices', {[1 5]}, 'Value', {1})), 'nuga:ValueError');
            tc.verifyError(@() s.subspaceFromBladeTerms(struct('Indices', {[1 2], 3}, 'Value', {1, 1})), 'nuga:ValueError');
            b = s.bivectorSubspaceFromMatrix(r.Bs);
            tc.near(b.BasisMatrix, r.bsm_basis, 1e-13, 'bivector subspace from matrix (basis)');
            tc.near(b.Weight, r.bsm_w, 1e-13, 'bivector subspace from matrix (weight)');
            tc.verifyError(@() s.bivectorSubspaceFromMatrix(r.K4), 'nuga:ValueError');     % not simple
            tc.verifyEqual(s.bivectorSubspaceFromMatrix(zeros(4)).Weight, 0.0);
            s3 = nuga.GrassmannSpace.grassmann(3);
            b3 = s3.bivectorSubspace3d(0.5, -1.0, 2.0);
            tc.near(b3.BasisMatrix, r.b3_basis, 1e-14, 'bivector 3d basis');
            tc.near(b3.Weight, r.b3_w, 1e-14, 'bivector 3d weight');
            tc.near(tc.plucker(b3), r.b3_plucker, 1e-14, 'bivector 3d Plucker');
            tc.verifyError(@() s.bivectorSubspace3d(1, 2, 3), 'nuga:RuntimeError');
            tc.verifyEqual(s3.trivector3d(2.0).Weight, 2.0);
            tc.verifyEqual(nuga.GrassmannSpace.grassmann(2).bivectorSubspace2d(-1.0).Weight, -1.0);
            tc.near(tc.plucker(s.bivectorSubspace(r.u, r.v, 2.0)), r.bvs_plucker, 1e-13, 'bivectorSubspace');
            counts = zeros(1, 6);
            for g = 0:4
                counts(g + 1) = numel(s.basisSubspaces(g));
            end
            counts(6) = numel(s.basisSubspaces());
            tc.verifyEqual(counts(:), r.bss_count);
            list = s.basisSubspaces(2);
            for k = 1:numel(list)
                tc.verifyEqual(list{k}.BasisMatrix, r.bss2(:, :, k));
            end
            tc.verifyEqual(s.basisSubspace(1, 3, 'Weight', 2.0).BasisMatrix, r.mq_bcv);
            tc.near(tc.projector(s.subspaceFromRows(r.Fa.').BasisMatrix), tc.projector(r.Fa), 1e-13, 'subspaceFromRows');
            tc.near(tc.projector(s.subspaceFromColumns(r.Fa).BasisMatrix), tc.projector(r.Fa), 1e-13, 'subspaceFromColumns');
            tc.near(tc.projector(s.subspace({r.Fa(:, 1), r.Fa(:, 2)}).BasisMatrix), tc.projector(r.Fa), 1e-13, 'subspace(cell)');
            p = s.subspace(r.Fa, 1.3, true);
            q = s.subspace(p);
            tc.verifyEqual(q.BasisMatrix, p.BasisMatrix);
            tc.verifyEqual(q.Weight, 1.3);
            tc.verifyEqual(s.scalarZero().Weight, 0.0);
            tc.verifyEqual(s.pseudoscalar(2.0).SubspaceDimensions, 4);
            tc.verifyEqual(size(s.concatenateBases(p, s.vector(r.u))), [4 3]);
            tc.verifyError(@() s.concatenateBases(), 'nuga:ValueError');
        end

        function gaText(tc)
            tc.needs('GrassmannSubspace');
            tc.verifyEqual(tc.S.toGaText([1.0, 0.0, -2.0, 0.5]), tc.R.text_u);
        end

        function pointFitting(tc)
            tc.needs('GrassmannSubspace');
            s = tc.S;
            r = tc.R;
            pts = r.pts;
            tc.near(tc.projector(s.subspaceFromPoints(pts, 2).BasisMatrix), r.pf_sfp_P, 1e-12, 'subspaceFromPoints');
            tc.near(tc.projector(s.subspaceFromPoints(num2cell(pts, 1), 2).BasisMatrix), r.pf_sfp_P, 1e-12, 'subspaceFromPoints (cell)');
            tc.verifyError(@() s.subspaceFromPoints(pts, 5), 'nuga:ValueError');
            [sub, center] = s.getAffineFlatAttitudeCenter(pts(:, 1:3));
            tc.near(tc.projector(sub.BasisMatrix), r.pf_att_P, 1e-12, 'attitude');
            tc.near(center, r.pf_att_c, 1e-14, 'center');
            [normal, dist] = s.getAffineFlatNormalDistance(pts(:, 1:4));
            tc.near(tc.projector(normal.BasisMatrix), r.pf_nd_P, 1e-12, 'normal');
            tc.near(abs(dist), r.pf_nd_absdist, 1e-12, '|distance|');
            tc.near(dist * normal.basisVector(1), r.pf_nd_signed, 1e-12, 'signed distance * normal');
            [sub, center, radius] = s.getSubspaceSphere(pts(:, 1:4));
            tc.near(tc.projector(sub.BasisMatrix), r.pf_sph_P, 1e-12, 'sphere subspace');
            tc.near(center, r.pf_sph_c, 1e-12, 'sphere center');
            tc.near(radius, r.pf_sph_r, 1e-12, 'sphere radius');
            [sub, center, radius] = s.getSubspaceSphere(pts(:, 1));
            tc.verifyEqual(center, r.pf_sph1_c);
            tc.verifyEqual(radius, r.pf_sph1_r);
            tc.verifyEqual(sub.SubspaceDimensions, r.pf_sph1_k);
            tc.verifyError(@() s.getAffineFlatAttitudeCenter(zeros(4, 0)), 'nuga:ValueError');
        end

        function eigenspaces(tc)
            tc.needs('GrassmannSubspace');
            r = tc.R;
            names = tc.cellNames('e_names');
            for k = 1:numel(names)
                tag = names{k};
                m = r.(['e_' tag]);
                n = size(m, 1);
                sp = nuga.GrassmannSpace.grassmann(n);
                tol = tc.eigTol(tag);
                kinds = {'gen', 'std'};
                for q = 1:2
                    if q == 1
                        res = sp.getGeneralizedEigenspaces(m);
                        tc.verifyEqual(numel(sp.getInvariantEigenspaces(m)), numel(res));
                    else
                        res = sp.getStandardEigenspaces(m);
                    end
                    id = [tag ' ' kinds{q}];
                    expVals = r.(['e_' tag '_' kinds{q} '_vals']);
                    expP = r.(['e_' tag '_' kinds{q} '_P']);
                    expDims = r.(['e_' tag '_' kinds{q} '_dims']);
                    tc.verifyEqual(numel(res), numel(expVals), ['count ' id]);
                    if numel(res) ~= numel(expVals)
                        continue;
                    end
                    [vals, order] = tc.sortedEigenvalues([res.Eigenvalue]);
                    tc.near([real(vals), imag(vals)], [real(expVals(:)), imag(expVals(:))], tol, ['eigenvalues ' id]);
                    for e = 1:numel(order)
                        B = res(order(e)).Subspace.BasisMatrix;
                        tc.verifyEqual(size(B, 2), expDims(e), sprintf('dimension %s %d', id, e));
                        tc.near(tc.projector(B), expP(:, :, e), 1e-8, sprintf('projector %s %d', id, e));
                    end
                end
            end
            tc.verifyError(@() tc.S.getGeneralizedEigenspaces(ones(3, 2)), 'nuga:ValueError');
            tc.verifyEqual(numel(tc.S.getStandardEigenspaces(zeros(0, 0))), 0);
        end

        function similitudes(tc)
            tc.needs('GrassmannSubspace', 'GrassmannSimilitude', 'GrassmannBivector');
            s = tc.S;
            r = tc.R;
            tc.near(s.similitudeFromBivectorMatrix(r.Krot).getIsometryMatrix(), r.sim_fbm, 1e-12, 'similitudeFromBivectorMatrix');
            tc.near(s.similitudeFromIsometryMatrix(r.iF4, 2.0).getSimilarityMatrix(), r.sim_fim, 1e-12, 'similitudeFromIsometryMatrix');
            sm = s.similitudeFromSimilarityMatrix(2.5 * r.iR4);
            tc.near(sm.getSimilarityMatrix(), r.sim_fsm, 1e-12, 'similitudeFromSimilarityMatrix');
            tc.near(sm.ScalingFactor, r.sim_fsm_scale, 1e-14, 'similarity scale');
            plane = s.subspace(r.Fa, 1.3, true);
            plane2 = s.subspace(r.Fb, -0.4, true);
            fb = s.similitudeFromBivector(plane, 1.5);
            tc.near(fb.getSimilarityMatrix(), r.sim_fb_blade, 1e-13, 'similitudeFromBivector (blade)');
            tc.near(fb.ReflectionVectorsMatrix, r.sim_fb_blade_normals, 1e-14, 'similitudeFromBivector normals');
            tc.near(s.similitudeFromBivector(s.bivector(r.Krot)).getIsometryMatrix(), r.sim_fb_biv, 1e-12, 'similitudeFromBivector (bivector)');
            tc.near(s.rotation(plane, 0.8).getIsometryMatrix(), r.sim_rot, 1e-13, 'rotation');
            tc.near(s.compositeRotation(struct('Plane', {plane, plane2}, 'Angle', {0.8, -1.1})).getIsometryMatrix(), ...
                r.sim_crot, 1e-13, 'compositeRotation (struct)');
            tc.near(s.compositeRotation(plane, 0.8, plane2, -1.1).getIsometryMatrix(), r.sim_crot, 1e-13, 'compositeRotation (pairs)');
            tc.near(s.compositeRotation({{plane, 0.8}, {plane2, -1.1}}).getIsometryMatrix(), r.sim_crot, 1e-13, 'compositeRotation (cells)');
            line = s.vector(r.u);
            tc.near(s.reflection(line).getIsometryMatrix(), r.sim_refl_line, 1e-12, 'reflection in a line');
            tc.near(s.reflection(plane).getIsometryMatrix(), r.sim_refl_plane, 1e-12, 'reflection in a plane');
            tc.near(s.compositeReflection(line, plane).getIsometryMatrix(), r.sim_crefl, 1e-12, 'compositeReflection');
            tc.near(s.compositeReflection({line, plane}).getIsometryMatrix(), r.sim_crefl, 1e-12, 'compositeReflection (cell)');
            tc.near(s.identitySimilitude(3.0).getSimilarityMatrix(), r.sim_id, 0, 'identitySimilitude');
            tc.verifyError(@() s.rotation(line, 1.0), 'nuga:ValueError');
            tc.verifyError(@() s.similitudeFromIsometryMatrix(r.iA4, 1.0), 'nuga:ValueError');
            tc.verifyError(@() s.similitudeFromSimilarityMatrix(zeros(4)), 'nuga:ValueError');
            tc.verifyError(@() s.compositeRotation(), 'nuga:ValueError');
            % bivector conversions
            tc.near(s.bivectorFromRotorMatrix(r.Rrot).CoefficientsMatrix, r.bv_from_rotor, 1e-12, 'bivectorFromRotorMatrix');
            tc.near(s.bivectorFromOuterProduct(r.u, r.v).CoefficientsMatrix, r.bv_from_outer, 1e-15, 'bivectorFromOuterProduct');
            tc.near(s.bivectorFromSubspace(plane).CoefficientsMatrix, r.bv_from_sub, 1e-15, 'bivectorFromSubspace');
            tc.near(s.bivectorFromSubspaceSum({plane, plane2}).CoefficientsMatrix, r.bv_from_subsum, 1e-15, 'bivectorFromSubspaceSum');
            tc.near(s.bivectorFromRotorSimilitude(s.similitudeFromBivectorMatrix(r.Krot)).CoefficientsMatrix, ...
                r.bv_from_rotsim, 1e-11, 'bivectorFromRotorSimilitude');
            tc.verifyEqual(s.zeroBivector().CoefficientsMatrix, zeros(4));
            tc.verifyError(@() s.bivectorFromSubspace(line), 'nuga:ValueError');
        end

        function randomObjects(tc)
            tc.needs('GrassmannSubspace', 'GrassmannSimilitude', 'GrassmannBivector');
            s = tc.S;
            rs = RandStream('mt19937ar', 'Seed', 7);
            K = s.randomBivectorMatrix(rs);
            tc.verifyTrue(s.isSkewSymmetric(K));
            sim = s.randomSimilitude(rs, 3, 2.0);
            N = sim.ReflectionVectorsMatrix;
            tc.near(N.' * N, eye(3), 1e-13, 'randomSimilitude normals orthonormal');
            sim = s.randomSimilitudeWithLog(rs, 2, 1.5);
            tc.verifyEqual(size(sim.ReflectionVectorsMatrix, 2), 2);
            tc.verifyError(@() s.randomSimilitudeWithLog(rs, 3, 1.0), 'nuga:ValueError');
            tc.verifyError(@() s.randomSimilitude(rs, 5), 'nuga:ValueError');
            tc.verifyEqual(s.randomScalar(rs).SubspaceDimensions, 0);
            tc.verifyEqual(s.randomVector(rs).SubspaceDimensions, 1);
            tc.verifyEqual(s.randomBivectorSubspace(rs).SubspaceDimensions, 2);
            tc.verifyEqual(s.randomHyperplane(rs).SubspaceDimensions, 3);
            tc.verifyEqual(s.randomSubspace(3, rs).SubspaceDimensions, 3);
            tc.verifyError(@() s.randomSubspace(5, rs), 'nuga:ValueError');
            tc.verifyEqual(size(s.randomBivector(rs).CoefficientsMatrix), [4 4]);
        end

        function randomOrthonormal(tc)
            tc.needs('CanonicalQuadraticSpace');
            Q = tc.S.randomOrthonormalMatrix(RandStream('mt19937ar', 'Seed', 3));
            tc.verifyTrue(tc.S.isBivectorExp(Q));
        end
    end
end
