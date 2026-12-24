classdef RotorPipelineTracer
    %ROTORPIPELINETRACER Accuracy of each stage of the Witt rotor pipeline exp -> reflection decomposition -> log.
    %   Port of validations/rotor_pipeline_tracer.py (C# Validations/RotorPipelineTracer.cs), on
    %   random small bivectors. Stand-ins for the GAFL matrix functions of the C# script:
    %   * ExpOfWittMetricSkewSymmetric -> nuga.WittQuadraticSpace.expOfIsometryGeneratorCore;
    %   * ExpViaScalingAndSquaring -> nuga.validations.CrossRepCommon.referenceExp;
    %   * LogOfMatrix -> logm (real part).
    %
    %   errors = nuga.validations.RotorPipelineTracer.trace(p = 5, q = 2, iterations = 100, out = print)
    %   returns a struct with fields Exp, Decomposition, Log and EndToEnd (Python dict keys exp,
    %   decomposition, log, end_to_end); the command-line suite counts the values not below 1e-10.

    methods (Static)
        function errors = trace(p, q, iterations, out)
            %TRACE Maximum residual of each pipeline stage over iterations random Witt bivectors.
            if nargin < 1 || isempty(p), p = 5; end
            if nargin < 2 || isempty(q), q = 2; end
            if nargin < 3 || isempty(iterations), iterations = 100; end
            if nargin < 4 || isempty(out), out = @(s) fprintf('%s\n', s); end
            l2 = @nuga.validations.RotorPipelineTracer.l2;
            refExp = @nuga.validations.CrossRepCommon.referenceExp;
            space = nuga.WittQuadraticSpace.witt(p, q);
            rng = nuga.validations.CsRandom(42).Generator;
            dim = p + q;

            % Witt metric M (null-pair swap), built locally as in C# (assumes q <= p).
            m = zeros(dim, dim);
            for i = 1:q
                m(2 * i - 1, 2 * i) = 1.0;
                m(2 * i, 2 * i - 1) = 1.0;
            end
            for i = (2 * q + 1):dim
                m(i, i) = 1.0;
            end

            eExp = 0.0;
            eDecomp = 0.0;
            eLog = 0.0;
            eEnd = 0.0;
            worstL = [];
            worstR = [];
            for it = 1:iterations
                c = space.randomBivector(rng, -0.5, 0.5).CoefficientsMatrix;
                l = space.bivectorIsometryGeneratorFromCoefficientsMatrix(c);
                r = space.expOfIsometryGeneratorCore(l);

                e1 = l2(r - refExp(l));                                         % [1] exp fidelity
                if e1 > eExp
                    eExp = e1;
                    worstL = l;
                    worstR = r;
                end
                r2 = space.similitudeFromIsometryMatrix(r, 1).getIsometryMatrix();   % [2] decomposition
                eDecomp = nuga.validations.RotorPipelineTracer.pyMax(eDecomp, l2(r - r2));
                eLog = nuga.validations.RotorPipelineTracer.pyMax(eLog, l2(real(logm(r)) - l));   % [3] log
                eEnd = nuga.validations.RotorPipelineTracer.pyMax(eEnd, ...
                    l2(c - space.bivectorFromRotorMatrix(r).CoefficientsMatrix));     % [4] end to end
            end

            f = @(x) nuga.validations.CrossRepCommon.formatE(x, 0, 3);
            out(sprintf('[1] exp fidelity     ||R - exp(L)||           : %s', f(eExp)));
            out(sprintf('[2] decomp fidelity  ||R - reconstruction||   : %s', f(eDecomp)));
            out(sprintf('[3] log fidelity     ||LogOfMatrix(R) - L||   : %s', f(eLog)));
            out(sprintf('[4] end-to-end       ||C - Log(exp(C*M))*M||  : %s', f(eEnd)));

            if eExp > 1e-9 && ~isempty(worstR)
                i = eye(dim);
                out(sprintf('\nFingerprints of worst exp failure (||L||_F = %.3f):', l2(worstL)));
                out(sprintf('    exp(L)  [correct] : %s', f(l2(worstR - refExp(worstL)))));
                out(sprintf('    exp(L^T)          : %s', f(l2(worstR - refExp(worstL')))));
                out(sprintf('    exp(-L)           : %s', f(l2(worstR - refExp(-worstL)))));
                out(sprintf('    M*exp(L)*M        : %s', f(l2(worstR - m * refExp(worstL) * m))));
                out(sprintf('    cayley(L)         : %s', ...
                    f(l2(worstR - inv(i - worstL * 0.5) * (i + worstL * 0.5))))); %#ok<MINV> as Python
            end
            errors = struct('Exp', eExp, 'Decomposition', eDecomp, 'Log', eLog, 'EndToEnd', eEnd);
        end
    end

    methods (Static, Hidden)
        function m = pyMax(a, b)
            %PYMAX Python max(a, b): b only when b > a.
            if b > a
                m = b;
            else
                m = a;
            end
        end

        function x = l2(m)
            %L2 Spectral norm of a matrix, Euclidean norm of a vector (Python _l2).
            m = double(m);
            if isvector(m)
                x = norm(m);
            else
                x = norm(m, 2);
            end
        end
    end
end
