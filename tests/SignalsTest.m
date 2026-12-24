classdef SignalsTest < NewModulesTestCase
    %SIGNALSTEST Vector-valued convolution and Fourier transforms of nuga.signals.
    %   NuGApy stores one sample in each row and MATLAB one in each column, so the reference data
    %   are transposed here.

    methods (TestClassSetup)
        function load(tc)
            tc.loadReference();
        end
    end

    methods (Test)
        function polarFunctionsLikePython(tc)
            for c = tc.cases('signals_polar')
                [x, r] = deal(c{1}.in, c{1}.out);
                p = nuga.signals.PolarDecomposition(x.x.', 'Reference', x.reference + 1);
                names = struct('Magnitudes', 'magnitudes', 'Cosines', 'cosines', 'Sines', 'sines', 'Angles', 'angles', 'Status', 'status');
                for name = fieldnames(names).'
                    tc.close(p.(name{1}), r.(names.(name{1})), 1e-14, [c{1}.id ' ' name{1}]);
                end
                tc.close(p.PlaneVectors, r.plane_vectors.', 1e-14, [c{1}.id ' planes']);
            end
            for c = tc.cases('signals_matrices')
                [x, r, o] = tc.unpack(c{1});
                if tc.failsLikePython(@() tc.call('polarRotationMatrices', x.x.', o{:}), r), continue; end
                tc.close(tc.call('polarRotationMatrices', x.x.', o{:}), permute(r.rotation, [2 3 1]), 1e-14, c{1}.id);
                tc.close(tc.call('polarSimilarityMatrices', x.x.', o{:}), permute(r.similarity, [2 3 1]), 1e-14, c{1}.id);
            end
            for c = tc.cases('signals_normals')
                [x, r, o] = tc.unpack(c{1});
                if tc.failsLikePython(@() tc.call('polarReflectionNormals', x.x.', o{:}), r), continue; end
                [normals, scaling, active] = nuga.signals.VectorSignals.polarReflectionNormals(x.x.', o{:});
                expected = permute(r.normals, [3 2 1]);
                tc.verifyEqual(active(:), logical(r.active(:)), c{1}.id);
                tc.close(normals(:, :, active), expected(:, :, active), 1e-14, c{1}.id);
                tc.close(scaling, r.scaling, 1e-14, c{1}.id);
            end
            for c = tc.cases('signals_scale_rotate')
                [x, r, o] = tc.unpack(c{1});
                if tc.failsLikePython(@() tc.call('scaleRotate', x.x.', x.v.', o{:}), r), continue; end
                tc.close(tc.call('scaleRotate', x.x.', x.v.', o{:}), r.y.', 1e-14, c{1}.id);
            end
            for c = tc.cases('signals_map_reflections')
                [x, r] = deal(c{1}.in, c{1}.out);
                tc.close(tc.call('mapVectorsByReflections', permute(x.normals, [3 2 1]), x.scaling, x.v.'), r.y.', 1e-13, c{1}.id);
            end
        end

        function convolutionsLikePython(tc)
            for c = tc.cases('signals_vv_convolve')
                [x, r, o] = tc.unpack(c{1});
                o = [o, {'Method', x.method}]; %#ok<AGROW>
                if tc.failsLikePython(@() tc.call('vvConvolve', x.x.', x.h.', x.dt, o{:}), r), continue; end
                [y, info] = nuga.signals.VectorSignals.vvConvolve(x.x.', x.h.', x.dt, o{:});
                tc.close(y, r.y.', 1e-13, c{1}.id);
                tc.verifyEqual([info.ZeroCount, info.AntipodalCount], [r.zero_count, r.antipodal_count], c{1}.id);
                tc.verifyEqual(info.Method, r.method, c{1}.id);
            end
            for c = tc.cases('signals_vv_convolve_at')
                [x, r, o] = tc.unpack(c{1});
                tc.close(tc.call('vvConvolveAt', x.x.', x.h.', x.dt, x.indices + 1, o{:}), r.y.', 1e-13, c{1}.id);
            end
            for c = tc.cases('signals_matrix_convolve')
                [x, r] = deal(c{1}.in, c{1}.out);
                tc.close(tc.call('matrixSequenceConvolve', permute(x.s, [2 3 1]), x.h.', x.dt, x.method), r.y.', 1e-13, c{1}.id);
            end
        end

        function spectraLikePython(tc)
            for c = tc.cases('signals_planar_spectra')
                [x, r] = deal(c{1}.in, c{1}.out);
                Z = tc.call('planarSpectra', x.x.', x.dt, x.t0, x.omegas, tc.planes(x.planes));
                tc.close([real(Z(:)); imag(Z(:))], [r.re(:); r.im(:)], 1e-12, c{1}.id);
            end
            for c = tc.cases('signals_planar_dft')
                [x, r] = deal(c{1}.in, c{1}.out);
                planes = tc.planes(x.planes);
                [omegas, Z] = nuga.signals.VectorSignals.planarSpectraDft(x.x.', x.dt, x.t0, planes);
                tc.close(omegas, r.omegas, 1e-13, c{1}.id);
                tc.close([real(Z(:)); imag(Z(:))], [r.re(:); r.im(:)], 1e-12, c{1}.id);
                if isempty(planes), planes = size(x.x, 2); end
                tc.close(tc.call('planarInverseDft', Z, x.dt, x.t0, planes), r.inverse.', 1e-12, c{1}.id);
            end
            for c = tc.cases('signals_sandwich')
                [x, r] = deal(c{1}.in, c{1}.out);
                tc.close(tc.call('sandwichFourierTransform', x.x.', x.dt, x.t0, x.plane.', x.omegas), r.f.', 1e-12, c{1}.id);
            end
            for c = tc.cases('signals_invariant_planes')
                [x, r] = deal(c{1}.in, c{1}.out);
                space = nuga.EuclideanQuadraticSpace.euclidean(size(x.c, 1));
                [planes, rates] = nuga.signals.VectorSignals.invariantPlanes(space.bivector(x.c));
                [rates, order] = sort(abs(rates));
                tc.close(rates, r.rates, 1e-13, c{1}.id);
                for k = 1:numel(order)
                    P = planes(:, :, order(k));
                    tc.close(P * P.', reshape(r.projections(k, :, :), size(P, 1), size(P, 1)), 1e-12, c{1}.id);
                end
            end
        end

        function agreesWithTheSimilitudes(tc)
            rng = RandStream('mt19937ar', 'Seed', 11);
            space = nuga.EuclideanQuadraticSpace.euclidean(3);
            x = [randn(rng, 3, 6), [2; 0; 0], [-1; 0; 0], [0; 0; 0]];
            v = randn(rng, 3, 9);
            maps = tc.call('polarSimilitudes', space, x);
            y = tc.call('scaleRotate', x, v);
            for k = 1:7
                tc.close(maps{k}.mapVector(v(:, k)), y(:, k), 1e-13, 'similitude');
                tc.close(maps{k}.mapVector([1; 0; 0]), x(:, k), 1e-13, 'reference');
            end
            tc.verifyTrue(isempty(maps{8}) && isempty(maps{9}));
            tc.verifyEqual(y(:, 8:9), zeros(3, 2));
            % In the plane the convolution is that of complex numbers
            x = randn(rng, 2, 50); h = randn(rng, 2, 20);
            z = conv(complex(x(1, :), x(2, :)), complex(h(1, :), h(2, :)));
            for method = {'direct', 'fft'}
                y = tc.call('vvConvolve', x, h, 0.5, 'Method', method{1});
                tc.close(y, 0.5 * [real(z(1:50)); imag(z(1:50))], 1e-13, method{1});
            end
            tc.verifyError(@() tc.call('scaleRotate', [-1; 0], [1; 0], 'Antipodal', 'raise'), 'nuga:ValueError');
            tc.verifyError(@() tc.call('scaleRotate', [1; 0], [1; 0], 'Refrence', 1), 'nuga:ValueError');
            tc.verifyError(@() tc.call('vvConvolve', x, h, 0), 'nuga:ValueError');
        end
    end

    methods
        function varargout = call(~, name, varargin)
            %CALL A function of nuga.signals.VectorSignals.
            [varargout{1:max(1, nargout)}] = feval(['nuga.signals.VectorSignals.' name], varargin{:});
        end

        function [x, r, o] = unpack(~, c)
            %UNPACK Inputs, outputs and the options of a case.
            x = c.in;
            r = c.out;
            o = {'Reference', x.reference + 1};
            if isfield(x, 'antipodal'), o = [o, {'Antipodal', x.antipodal}]; end
        end

        function P = planes(~, P)
            %PLANES P x 2 x n reference planes as an n x 2 x P array; jsondecode drops the last size when it is 1.
            if ~isempty(P), P = permute(P, [3 2 1]); end
        end

        function tf = failsLikePython(tc, f, r)
            %FAILSLIKEPYTHON True if NuGApy raised an error; then the function must do the same.
            tf = isfield(r, 'error');
            if tf, tc.verifyError(f, 'nuga:ValueError'); end
        end
    end
end
