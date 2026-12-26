classdef RotatingFrameFilter < handle
    %ROTATINGFRAMEFILTER A Kalman filter for a system whose matrices are constant in a frame that turns by the same rotation in each step.
    %   f = nuga.filtering.RotatingFrameFilter(mean, covariance, F, noise, H, measurementNoise, rotation, measurementRotation, ...
    %           'UsesSteadyGain', false, 'KeepHistory', true)
    %
    %     predict update estimate frameEstimate frame smooth steadyState
    %     frameRotation complexStructure mirrorParts                       (static)
    %
    %   In the frame, x' = F x + c + w and z = H x + v with constant matrices. The state in the frame that stands still is T^k x and
    %   the measurement is S^k z in the step k. rotation and measurementRotation are the orthogonal matrices T and S, for example from
    %   frameRotation. The filter works in the frame, so it needs no matrices that depend on time, and it has a steady state even if
    %   the system seen from outside has none.
    %
    %   If UsesSteadyGain is true, the filter has the gain of the steady state from the beginning. Then only the mean changes, which is
    %   as cheap as a fixed controller, but the start is not optimal.
    %
    %   Example: a dq model whose noise is larger in the direction d
    %     T = nuga.filtering.RotatingFrameFilter.frameRotation(2 * pi * 50 * 1e-4);
    %     f = nuga.filtering.RotatingFrameFilter([0; 0], 1, 0.99 * eye(2), [1e-4; 1e-5], eye(2), 1e-2, T, T);
    %     f.predict(); f.update([0.1; 0.2]);
    %     f.estimate().Mean
    %
    %   See also nuga.filtering.LinearKalmanFilter, nuga.symmetry.RotatingFrameOperator.

    properties (SetAccess = private)
        Step                    % the nuga.filtering.FilterStep in the frame
        Rotation
        MeasurementRotation
    end

    properties (Dependent)
        LogLikelihood           % the sum of the logarithms of the densities of all measurements
    end

    properties (Access = private)
        Turn
        MeasurementTurn
        Path = {}
        Count = 0
        Steady = []
        Filter
        KeepsHistory = true
    end

    methods
        function obj = RotatingFrameFilter(mean, covariance, F, noise, H, measurementNoise, rotation, measurementRotation, varargin)
            if nargin == 0, return; end
            o = nuga.filtering.Support.options(struct('UsesSteadyGain', false, 'KeepHistory', true), varargin);
            if isa(noise, 'nuga.filtering.NoiseEstimate') || isa(noise, 'nuga.filtering.MappedNoise') || ...
                    isa(measurementNoise, 'nuga.filtering.NoiseEstimate') || isa(measurementNoise, 'nuga.filtering.MappedNoise')
                error('nuga:ValueError', 'This filter needs known noises.');
            end
            obj.Step = nuga.filtering.FilterStep(F, noise, H, measurementNoise);
            pairs = {rotation, size(F, 1); measurementRotation, size(H, 1)};
            for i = 1:2
                T = pairs{i, 1}; k = pairs{i, 2};
                if ~isequal(size(T), [k k]) || nuga.filtering.Support.largest(T * T.' - eye(k)) > 1e-12
                    error('nuga:ValueError', 'A rotation must be an orthogonal matrix with the size of the state or of the measurement.');
                end
            end
            obj.Rotation = rotation; obj.MeasurementRotation = measurementRotation;
            obj.Turn = eye(size(F, 1)); obj.MeasurementTurn = eye(size(H, 1));
            obj.KeepsHistory = o.KeepHistory && ~o.UsesSteadyGain;
            if o.UsesSteadyGain
                obj.Steady = obj.steadyState();
                if ~obj.Steady.IsStable, error('nuga:ValueError', 'The filter has no stable steady state.'); end
                covariance = obj.Steady.Estimate;
            end
            obj.Path = {obj.Turn};
            obj.Filter = nuga.filtering.LinearKalmanFilter(mean, covariance, 'KeepHistory', obj.KeepsHistory);
        end

        function v = get.LogLikelihood(obj), v = obj.Filter.LogLikelihood; end

        function r = steadyState(obj)
            %STEADYSTATE The covariances and the gain after a long time, in the frame, a struct like that of nuga.filtering.FilterStep.
            r = obj.Step.steadyState();
        end

        function predict(obj, offset)
            %PREDICT One step in time. offset is the vector c in the frame, for example a known input.
            if nargin < 2, offset = []; end
            s = obj.Step;
            if isempty(obj.Steady)
                obj.Filter.predict(s.Matrix, s.Noise, 'Offset', offset);
            else
                m = s.Matrix * obj.Filter.Mean;
                if ~isempty(offset), m = m + offset(:); end
                obj.Filter.restart(m, obj.Steady.Prediction);
            end
            obj.Count = obj.Count + 1;
            obj.Turn = obj.Rotation * obj.Turn;
            obj.MeasurementTurn = obj.MeasurementRotation * obj.MeasurementTurn;
            if mod(obj.Count, 64) == 0
                % One Newton step removes the rounding errors that would make the products lose their orthogonality.
                T = obj.Turn; obj.Turn = 1.5 * T - 0.5 * (T * T.') * T;
                T = obj.MeasurementTurn; obj.MeasurementTurn = 1.5 * T - 0.5 * (T * T.') * T;
            end
            if obj.KeepsHistory, obj.Path{end + 1} = obj.Turn; end
        end

        function r = update(obj, z, varargin)
            %UPDATE Use a measurement in the frame that stands still.
            %   r = f.update(z, 'Gate', probability, 'Loss', loss)     is a nuga.filtering.UpdateResult
            %
            %   The values that are NaN are missing. With a steady gain, no values can be missing. The innovation of the result belongs
            %   to the turning frame. A robust Loss gives all values a common weight. It changes the gain, so a filter with a steady
            %   gain has none.
            o = nuga.filtering.Support.options(struct('Gate', [], 'Loss', []), varargin);
            if ~isempty(o.Loss) && ~isempty(obj.Steady), error('nuga:ValueError', 'A filter with a steady gain has no robust update.'); end
            z = z(:); s = obj.Step;
            present = ~isnan(z);
            if ~all(present)
                if ~isempty(obj.Steady), error('nuga:ValueError', 'A filter with a steady gain needs all values.'); end
                % The numbers that are present are combinations of the numbers in the frame.
                rows = obj.MeasurementTurn(present, :);
                r = obj.Filter.update(z(present), rows * s.MeasurementMatrix, s.MeasurementNoise.map(rows), varargin{:});
                return;
            end
            if ~isempty(obj.Steady), obj.Filter.restart(obj.Filter.Mean, obj.Steady.Prediction); end
            r = obj.Filter.update(obj.MeasurementTurn.' * z, s.MeasurementMatrix, s.MeasurementNoise, varargin{:});
            if ~isempty(obj.Steady) && r.IsAccepted, obj.Filter.restart(obj.Filter.Mean, obj.Steady.Estimate); end
        end

        function T = frame(obj)
            %FRAME The rotation from the turning frame to the one that stands still, at the present step.
            T = obj.Turn;
        end

        function g = frameEstimate(obj)
            %FRAMEESTIMATE The estimate in the turning frame, a nuga.filtering.Gaussian.
            g = obj.Filter.estimate();
        end

        function g = estimate(obj)
            %ESTIMATE The estimate in the frame that stands still, a nuga.filtering.Gaussian.
            g = turned(obj.Filter.estimate(), obj.Turn);
        end

        function g = smooth(obj, inFrame)
            %SMOOTH The estimates at the start and after each step in time, given all measurements up to now, as a cell row.
            %   They belong to the frame that stands still, or to the turning frame if inFrame is true.
            if ~obj.KeepsHistory, error('nuga:ValueError', 'The filter was made without a history.'); end
            g = obj.Filter.smooth();
            if nargin > 1 && inFrame, return; end
            for k = 1:numel(g), g{k} = turned(g{k}, obj.Path{k}); end
        end
    end

    methods (Static)
        function R = frameRotation(angle, copies)
            %FRAMEROTATION The rotation of [real(z); imag(z)] by exp(i * angle) for 1 or more complex numbers, such as dq vectors.
            if nargin < 2, copies = 1; end
            R = nuga.symmetry.Kernels.realify(exp(1i * angle) * eye(copies));
        end

        function J = complexStructure(copies)
            %COMPLEXSTRUCTURE The matrix of the multiplication by i on [real(z); imag(z)].
            if nargin < 1, copies = 1; end
            J = nuga.symmetry.Groups.quarterTurnMatrix(copies);
        end

        function [linear, mirror] = mirrorParts(covariance, J)
            %MIRRORPARTS The complex-linear part and the mirror part of a covariance in a turning frame (Theorem 5).
            %   J is the matrix of the multiplication by i, and complexStructure is the default. If the frame turns by exp(i*a) in each
            %   step, the first part is the mean covariance in the frame that stands still. The mirror part turns there twice as fast
            %   as the frame. It is zero if a complex filter is enough.
            P = covariance;
            if isa(P, 'nuga.filtering.Covariance'), P = P.matrix(); end
            if nargin < 2, J = nuga.symmetry.Groups.quarterTurnMatrix(size(P, 1) / 2); end
            linear = nuga.symmetry.Operators.complexLinearPart(P, J);
            mirror = nuga.symmetry.Operators.conjugateLinearPart(P, J);
        end
    end
end

function g = turned(g, T)
%TURNED The same uncertain vector in another frame.
g = nuga.filtering.Gaussian(T * g.Mean, nuga.filtering.Covariance(T * g.Covariance.Root, T * g.Covariance.Unknown));
end
